from __future__ import annotations

import math
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from src.model.config import ModelConfig
from src.model.layers import MLP, RMSNorm, RotaryEmbedding, TransformerBlock
from src.model.mhc import MHCStreamMerge
from src.model.moe import MoEMLP
from src.model.mtp import MTPHead


class SmallLM(nn.Module):
    """Minimal modern Dense / MoE+MTP / Gen-2 (mHC + QK-Norm + Gated Attn) Transformer LM."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.gradient_checkpointing = False
        self._last_loss_components: dict[str, float] = {}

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
        self.mhc_merge = (
            MHCStreamMerge(num_streams=config.mhc_num_streams)
            if config.use_mhc
            else None
        )
        self.norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.mtp_heads = nn.ModuleList(
            [MTPHead(config) for _ in range(config.num_mtp_heads)]
        )

        self.apply(self._init_weights)
        residual_std = 0.02 / math.sqrt(2 * config.n_layers)
        router_std = 0.02 / math.sqrt(config.d_model)

        for layer in self.layers:
            if hasattr(layer, "attn") and hasattr(layer.attn, "wo"):
                nn.init.normal_(layer.attn.wo.weight, mean=0.0, std=residual_std)
            if hasattr(layer, "attn") and hasattr(layer.attn, "attn_gate"):
                nn.init.constant_(layer.attn.attn_gate.bias, 1.0)
            if isinstance(layer.mlp, MoEMLP):
                nn.init.normal_(layer.mlp.router.weight, mean=0.0, std=router_std)
                for expert in (*layer.mlp.shared_experts, *layer.mlp.routed_experts):
                    nn.init.normal_(expert.down_proj.weight, mean=0.0, std=residual_std)
            elif hasattr(layer, "mlp") and hasattr(layer.mlp, "down_proj"):
                nn.init.normal_(layer.mlp.down_proj.weight, mean=0.0, std=residual_std)

        for head in self.mtp_heads:
            nn.init.normal_(head.block.attn.wo.weight, mean=0.0, std=residual_std)
            if hasattr(head.block.attn, "attn_gate"):
                nn.init.constant_(head.block.attn.attn_gate.bias, 1.0)
            if hasattr(head.block.mlp, "down_proj"):
                nn.init.normal_(head.block.mlp.down_proj.weight, mean=0.0, std=residual_std)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.tok_embeddings.weight

    def _build_block(self, layer_idx: int, config: ModelConfig) -> TransformerBlock:
        """Factory hook choosing Dense MLP or fine-grained MoEMLP per layer."""
        mlp_cls: type[nn.Module] = MoEMLP if config.is_moe_layer(layer_idx) else MLP
        return TransformerBlock(config, mlp_cls=mlp_cls)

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

    def reset_moe_stats(self) -> None:
        """Reset MoE routing counters and transient router z-loss references."""
        for layer in self.layers:
            if isinstance(layer.mlp, MoEMLP):
                layer.mlp.reset_stats()

    @torch.no_grad()
    def update_expert_biases(self) -> dict[str, float]:
        """Synchronize expert token counts across DDP ranks and update ALF-LB biases."""
        moe_layers: list[MoEMLP] = [
            layer.mlp for layer in self.layers if isinstance(layer.mlp, MoEMLP)
        ]
        if not moe_layers:
            return {}

        counts_mat = torch.stack([m._accum_expert_counts for m in moe_layers], dim=0)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(counts_mat, op=dist.ReduceOp.SUM)

        imbalances: list[float] = []
        max_biases: list[float] = []
        for idx, moe in enumerate(moe_layers):
            imbalance, max_bias = moe.apply_expert_bias_update(counts_mat[idx])
            moe._accum_expert_counts.zero_()
            imbalances.append(imbalance)
            max_biases.append(max_bias)

        return {
            "moe_load_imbalance": sum(imbalances) / len(imbalances),
            "moe_max_bias": max(max_biases),
        }

    def _clear_transient_z_losses(self) -> None:
        for layer in self.layers:
            if isinstance(layer.mlp, MoEMLP):
                layer.mlp._last_router_z_loss = None

    def _forward_hidden_with_aux(
        self,
        input_ids: torch.Tensor,
        collect_z_loss: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        _, seq_len = input_ids.shape
        if seq_len > self.config.max_seq_len:
            raise ValueError(
                f"Input sequence length ({seq_len}) exceeds max_seq_len ({self.config.max_seq_len})"
            )

        x = self.drop(self.tok_embeddings(input_ids))
        if self.mhc_merge is not None:
            x = x.unsqueeze(2).expand(-1, -1, self.config.mhc_num_streams, -1).contiguous()
        cos, sin = self.rope(seq_len, device=x.device)
        z_losses: list[torch.Tensor] = []

        for layer in self.layers:
            is_moe = isinstance(layer.mlp, MoEMLP)
            if self.gradient_checkpointing and self.training:
                if is_moe and collect_z_loss:
                    first_pass = {"v": True}

                    def _ckpt_moe(
                        h: torch.Tensor,
                        c: torch.Tensor,
                        s: torch.Tensor,
                        _layer: TransformerBlock = layer,
                        _fp: dict[str, bool] = first_pass,
                    ) -> tuple[torch.Tensor, torch.Tensor]:
                        track = _fp["v"]
                        _fp["v"] = False
                        out = _layer(h, c, s, track_aux=track)
                        z = _layer.mlp._last_router_z_loss  # type: ignore[attr-defined]
                        _layer.mlp._last_router_z_loss = None  # type: ignore[attr-defined]
                        if z is None:
                            z = out.new_zeros((), dtype=torch.float32)
                        return out, z

                    x, z_val = checkpoint(_ckpt_moe, x, cos, sin, use_reentrant=False)
                    z_losses.append(z_val)
                else:
                    first_pass = {"v": True}

                    def _ckpt_fn(
                        h: torch.Tensor,
                        c: torch.Tensor,
                        s: torch.Tensor,
                        _layer: TransformerBlock = layer,
                        _fp: dict[str, bool] = first_pass,
                    ) -> torch.Tensor:
                        track = _fp["v"]
                        _fp["v"] = False
                        out = _layer(h, c, s, track_aux=track)
                        if isinstance(_layer.mlp, MoEMLP):
                            _layer.mlp._last_router_z_loss = None
                        return out

                    x = checkpoint(_ckpt_fn, x, cos, sin, use_reentrant=False)
            else:
                x = layer(x, cos, sin, track_aux=self.training)
                if is_moe:
                    z = layer.mlp._last_router_z_loss  # type: ignore[attr-defined]
                    layer.mlp._last_router_z_loss = None  # type: ignore[attr-defined]
                    if collect_z_loss and self.training and z is not None:
                        z_losses.append(z)

        if self.mhc_merge is not None:
            x = self.mhc_merge(x)
        return self.norm(x), z_losses

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden, _ = self._forward_hidden_with_aux(input_ids, collect_z_loss=False)
        return hidden

    def compute_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        hidden_states: torch.Tensor | None = None,
        ignore_index: int = -100,
        input_ids: torch.Tensor | None = None,
        _router_z_losses: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Compute cross-entropy loss plus optional training MTP loss and Router Z-loss."""
        main_loss = F.cross_entropy(
            logits.float().view(-1, logits.size(-1)),
            targets.view(-1),
            ignore_index=ignore_index,
        )
        total_loss = main_loss
        mtp_loss_val = 0.0
        z_loss_val = 0.0

        if self.training:
            if (
                len(self.mtp_heads) > 0
                and self.config.mtp_loss_weight > 0.0
                and hidden_states is not None
            ):
                mtp_losses: list[torch.Tensor] = []
                prev_hidden = hidden_states
                seq_len = hidden_states.size(1)

                for k, head in enumerate(self.mtp_heads):
                    valid_len = seq_len - 1 - k
                    if valid_len >= 1:
                        prev_h = prev_hidden[:, :valid_len, :]
                        if input_ids is not None:
                            next_ids = input_ids[:, k + 1 : k + 1 + valid_len]
                        else:
                            next_ids = targets[:, k : k + valid_len].clamp(min=0)
                        mtp_targets = targets[:, k + 1 : k + 1 + valid_len]
                        next_emb = self.drop(self.tok_embeddings(next_ids))
                        cos, sin = self.rope(valid_len, device=prev_h.device)

                        if self.gradient_checkpointing:
                            mtp_h = checkpoint(
                                head,
                                prev_h,
                                next_emb,
                                cos,
                                sin,
                                use_reentrant=False,
                            )
                        else:
                            mtp_h = head(prev_h, next_emb, cos, sin)

                        prev_hidden = mtp_h
                        mtp_logits = self.lm_head(mtp_h)
                        if bool((mtp_targets != ignore_index).any().item()):
                            head_loss = F.cross_entropy(
                                mtp_logits.float().reshape(-1, mtp_logits.size(-1)),
                                mtp_targets.reshape(-1),
                                ignore_index=ignore_index,
                            )
                        else:
                            head_loss = 0.0 * mtp_logits.float().sum()
                        mtp_losses.append(head_loss)
                    else:
                        zero_head = 0.0 * sum(
                            p.reshape(-1)[0] for p in head.parameters()
                        )
                        mtp_losses.append(zero_head.float())

                if mtp_losses:
                    mtp_mean = sum(mtp_losses) / float(len(self.mtp_heads))
                    total_loss = total_loss + self.config.mtp_loss_weight * mtp_mean
                    mtp_loss_val = float(mtp_mean.detach().item())
            elif len(self.mtp_heads) > 0:
                zero_mtp = 0.0 * sum(
                    p.reshape(-1)[0] for p in self.mtp_heads.parameters()
                )
                total_loss = total_loss + zero_mtp.float()

            if self.config.use_moe:
                if _router_z_losses is None:
                    z_list = [
                        layer.mlp._last_router_z_loss
                        for layer in self.layers
                        if isinstance(layer.mlp, MoEMLP)
                        and layer.mlp._last_router_z_loss is not None
                    ]
                else:
                    z_list = _router_z_losses
                self._clear_transient_z_losses()

                if self.config.router_z_loss_coef > 0.0 and z_list:
                    z_mean = torch.stack(z_list).float().mean()
                    total_loss = total_loss + self.config.router_z_loss_coef * z_mean
                    z_loss_val = float(z_mean.detach().item())
        else:
            self._clear_transient_z_losses()

        self._last_loss_components = {
            "main_loss": float(main_loss.detach().item()),
            "mtp_loss": mtp_loss_val,
            "router_z_loss": z_loss_val,
        }
        return total_loss

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        collect_z = (
            targets is not None
            and self.training
            and self.config.use_moe
            and self.config.router_z_loss_coef > 0.0
        )
        hidden_states, z_losses = self._forward_hidden_with_aux(
            input_ids,
            collect_z_loss=collect_z,
        )
        logits = self.lm_head(hidden_states)
        loss = (
            self.compute_loss(
                logits,
                targets,
                hidden_states=hidden_states,
                input_ids=input_ids,
                _router_z_losses=z_losses,
            )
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

    def num_active_parameters(
        self,
        non_embedding: bool = False,
        include_mtp: bool = False,
    ) -> int:
        """Return parameter count activated per forward token during inference (or training w/ MTP)."""
        inactive_ids: set[int] = set()
        for layer in self.layers:
            if isinstance(layer.mlp, MoEMLP):
                n_inactive_routed = max(0, layer.mlp.num_routed_experts - layer.mlp.top_k)
                for expert in layer.mlp.routed_experts[:n_inactive_routed]:
                    for p in expert.parameters():
                        inactive_ids.add(id(p))

        if not include_mtp:
            for head in self.mtp_heads:
                for p in head.parameters():
                    inactive_ids.add(id(p))

        seen_ids: set[int] = set()
        active = 0
        for param in self.parameters():
            pid = id(param)
            if pid in seen_ids or pid in inactive_ids:
                continue
            seen_ids.add(pid)
            active += param.numel()

        if non_embedding and id(self.tok_embeddings.weight) not in inactive_ids:
            active -= self.tok_embeddings.weight.numel()
        return active

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int | None = 50,
        top_p: float | None = 0.95,
        eos_token_id: int | None = None,
        repetition_penalty: float = 1.0,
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
                next_token = sample_next_token(
                    next_logits,
                    idx,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                )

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


def apply_repetition_penalty(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    repetition_penalty: float,
) -> torch.Tensor:
    """Apply CTRL/HF-style repetition penalty without mutating input logits.

    Duplicate token IDs in ``token_ids`` are penalized exactly once per batch row.
    """
    if repetition_penalty <= 0.0:
        raise ValueError(
            f"repetition_penalty must be positive, got {repetition_penalty}"
        )
    if repetition_penalty == 1.0 or token_ids.numel() == 0:
        return logits

    scores = torch.gather(logits, 1, token_ids)
    penalized = torch.where(
        scores < 0,
        scores * repetition_penalty,
        scores / repetition_penalty,
    )
    out = logits.clone()
    out.scatter_(1, token_ids, penalized)
    return out


def sample_next_token(
    next_logits: torch.Tensor,
    context_ids: torch.Tensor,
    *,
    temperature: float = 0.8,
    top_k: int | None = 50,
    top_p: float | None = 0.95,
    repetition_penalty: float = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Apply repetition penalty, temperature, top-k, and top-p sampling to next-token logits."""
    logits = next_logits.float()
    if repetition_penalty != 1.0:
        logits = apply_repetition_penalty(logits, context_ids, repetition_penalty)

    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    logits = logits / temperature
    if top_k is not None and 0 < top_k < logits.size(-1):
        kth_vals, _ = torch.topk(logits, top_k, dim=-1)
        cutoff = kth_vals[:, [-1]]
        logits = logits.masked_fill(logits < cutoff, float("-inf"))
    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(
            logits, descending=True, dim=-1
        )
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        sorted_remove = cumulative_probs > top_p
        sorted_remove[:, 1:] = sorted_remove[:, :-1].clone()
        sorted_remove[:, 0] = False
        remove_mask = sorted_remove.scatter(1, sorted_indices, sorted_remove)
        logits = logits.masked_fill(remove_mask, float("-inf"))

    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator)


def sample_next_token_with_probs(
    next_logits: torch.Tensor,
    context_ids: torch.Tensor,
    *,
    temperature: float = 0.8,
    top_k: int | None = 50,
    top_p: float | None = 0.95,
    repetition_penalty: float = 1.0,
    top_n: int = 5,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, float, list[tuple[int, float]]]:
    """Sample a single next token and return its softmax probability plus top-N candidates."""
    logits = next_logits.float()
    if repetition_penalty != 1.0:
        logits = apply_repetition_penalty(logits, context_ids, repetition_penalty)

    if temperature <= 0.0:
        display_probs = F.softmax(logits, dim=-1)
        next_token = torch.argmax(logits, dim=-1, keepdim=True)
    else:
        scaled = logits / temperature
        display_probs = F.softmax(scaled, dim=-1)
        filtered = scaled.clone()
        if top_k is not None and 0 < top_k < filtered.size(-1):
            kth_vals, _ = torch.topk(filtered, top_k, dim=-1)
            cutoff = kth_vals[:, [-1]]
            filtered = filtered.masked_fill(filtered < cutoff, float("-inf"))
        if top_p is not None and 0.0 < top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(
                filtered, descending=True, dim=-1
            )
            sorted_probs = F.softmax(sorted_logits, dim=-1)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
            sorted_remove = cumulative_probs > top_p
            sorted_remove[:, 1:] = sorted_remove[:, :-1].clone()
            sorted_remove[:, 0] = False
            remove_mask = sorted_remove.scatter(1, sorted_indices, sorted_remove)
            filtered = filtered.masked_fill(remove_mask, float("-inf"))
        sample_probs = F.softmax(filtered, dim=-1)
        next_token = torch.multinomial(sample_probs, num_samples=1, generator=generator)

    chosen_id = int(next_token[0, 0].item())
    chosen_prob = float(display_probs[0, chosen_id].item())
    k = max(0, min(int(top_n), int(display_probs.size(-1))))
    if k > 0:
        top_vals, top_idxs = torch.topk(display_probs[0], k=k)
        top_candidates = [
            (int(tid.item()), float(prob.item()))
            for tid, prob in zip(top_idxs, top_vals)
        ]
    else:
        top_candidates = []
    return next_token, chosen_prob, top_candidates


