from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from src.model.config import ModelConfig
from src.model.layers import MLP, RMSNorm, RotaryEmbedding, TransformerBlock


class SmallLM(nn.Module):
    """Minimal modern Dense Transformer language model."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.gradient_checkpointing = False

        self.tok_embeddings = nn.Embedding(config.vocab_size, config.d_model)
        self.drop = nn.Dropout(config.dropout)
        self.rope = RotaryEmbedding(
            head_dim=config.head_dim,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta,
        )
        self.layers = nn.ModuleList(
            [self._build_block(i, config) for i in range(config.n_layers)]
        )
        self.norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        self.apply(self._init_weights)
        residual_std = 0.02 / math.sqrt(2 * config.n_layers)
        for layer in self.layers:
            if hasattr(layer, "attn") and hasattr(layer.attn, "wo"):
                nn.init.normal_(layer.attn.wo.weight, mean=0.0, std=residual_std)
            if hasattr(layer, "mlp") and hasattr(layer.mlp, "down_proj"):
                nn.init.normal_(layer.mlp.down_proj.weight, mean=0.0, std=residual_std)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.tok_embeddings.weight

    def _build_block(self, layer_idx: int, config: ModelConfig) -> TransformerBlock:
        """Factory hook for customizing blocks (e.g. MoE or Looped layers)."""
        del layer_idx
        return TransformerBlock(config, mlp_cls=MLP)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        self.gradient_checkpointing = enabled

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        _, seq_len = input_ids.shape
        if seq_len > self.config.max_seq_len:
            raise ValueError(
                f"Input sequence length ({seq_len}) exceeds max_seq_len ({self.config.max_seq_len})"
            )

        x = self.drop(self.tok_embeddings(input_ids))
        cos, sin = self.rope(seq_len, device=x.device)

        for layer in self.layers:
            if self.gradient_checkpointing and self.training:
                x = checkpoint(layer, x, cos, sin, use_reentrant=False)
            else:
                x = layer(x, cos, sin)

        return self.norm(x)

    def compute_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        hidden_states: torch.Tensor | None = None,
        ignore_index: int = -100,
    ) -> torch.Tensor:
        """Independent loss method (hook-ready for MTP or auxiliary losses)."""
        del hidden_states
        return F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            targets.view(-1),
            ignore_index=ignore_index,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        hidden_states = self.forward_hidden(input_ids)
        logits = self.lm_head(hidden_states)
        loss = (
            self.compute_loss(logits, targets, hidden_states=hidden_states)
            if targets is not None
            else None
        )
        return logits, loss

    def num_parameters(self, non_embedding: bool = False) -> int:
        seen_ids: set[int] = set()
        total = 0
        for param in self.parameters():
            pid = id(param)
            if pid not in seen_ids:
                seen_ids.add(pid)
                total += param.numel()
        if non_embedding:
            total -= self.tok_embeddings.weight.numel()
        return total

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int | None = 50,
        top_p: float | None = 0.95,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        if max_new_tokens <= 0:
            return input_ids

        was_training = self.training
        self.eval()
        try:
            idx = input_ids
            batch_size = idx.size(0)
            finished = torch.zeros(batch_size, dtype=torch.bool, device=idx.device)

            for _ in range(max_new_tokens):
                idx_cond = (
                    idx
                    if idx.size(1) <= self.config.max_seq_len
                    else idx[:, -self.config.max_seq_len :]
                )
                logits, _ = self(idx_cond)
                next_logits = logits[:, -1, :].float()

                if temperature <= 0.0:
                    next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
                else:
                    next_logits = next_logits / temperature
                    if top_k is not None and 0 < top_k < next_logits.size(-1):
                        kth_vals, _ = torch.topk(next_logits, top_k, dim=-1)
                        cutoff = kth_vals[:, [-1]]
                        next_logits = next_logits.masked_fill(
                            next_logits < cutoff, float("-inf")
                        )
                    if top_p is not None and 0.0 < top_p < 1.0:
                        sorted_logits, sorted_indices = torch.sort(
                            next_logits, descending=True, dim=-1
                        )
                        sorted_probs = F.softmax(sorted_logits, dim=-1)
                        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                        sorted_remove = cumulative_probs > top_p
                        sorted_remove[:, 1:] = sorted_remove[:, :-1].clone()
                        sorted_remove[:, 0] = False
                        remove_mask = sorted_remove.scatter(
                            1, sorted_indices, sorted_remove
                        )
                        next_logits = next_logits.masked_fill(
                            remove_mask, float("-inf")
                        )

                    probs = F.softmax(next_logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)

                if eos_token_id is not None:
                    next_token = torch.where(
                        finished.unsqueeze(1),
                        torch.full_like(next_token, eos_token_id),
                        next_token,
                    )
                    finished = finished | (next_token.squeeze(1) == eos_token_id)

                idx = torch.cat((idx, next_token), dim=1)
                if eos_token_id is not None and torch.all(finished):
                    break

            return idx
        finally:
            if was_training:
                self.train()
