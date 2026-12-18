from __future__ import annotations

import torch
import torch.nn as nn

from src.model.config import ModelConfig
from src.model.layers import MLP


class MoEMLP(nn.Module):
    """Fine-grained SwiGLU MoE layer with Shared Expert, ALF-LB routing, and optional Z-loss."""

    accepts_track_aux = True

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.num_shared_experts = int(config.num_shared_experts)
        self.num_routed_experts = int(config.num_routed_experts)
        self.top_k = int(config.moe_top_k)
        self.expert_hidden_dim = int(config.expert_hidden_dim)
        self.routed_scaling_factor = float(config.routed_scaling_factor)
        self.alf_lb_bias_lr = float(config.alf_lb_bias_lr)
        self.alf_lb_bias_clip = float(config.alf_lb_bias_clip)
        self.compute_z_loss = float(config.router_z_loss_coef) > 0.0

        self.shared_experts = nn.ModuleList(
            [
                MLP(config, hidden_dim=self.expert_hidden_dim)
                for _ in range(self.num_shared_experts)
            ]
        )
        self.routed_experts = nn.ModuleList(
            [
                MLP(config, hidden_dim=self.expert_hidden_dim)
                for _ in range(self.num_routed_experts)
            ]
        )
        self.router = nn.Linear(config.d_model, self.num_routed_experts, bias=False)

        self.register_buffer(
            "expert_bias",
            torch.zeros(self.num_routed_experts, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "_accum_expert_counts",
            torch.zeros(self.num_routed_experts, dtype=torch.float32),
            persistent=False,
        )
        self._last_router_z_loss: torch.Tensor | None = None
        self._last_load_imbalance: float = 1.0

    def reset_stats(self) -> None:
        """Reset accumulated per-step routing counts and transient z-loss reference."""
        self._accum_expert_counts.zero_()
        self._last_router_z_loss = None

    @torch.no_grad()
    def apply_expert_bias_update(self, counts: torch.Tensor | None = None) -> tuple[float, float]:
        """Apply ALF-LB non-gradient bias adjustment given global routed token counts."""
        resolved = counts if counts is not None else self._accum_expert_counts
        total = float(resolved.sum().item())
        if total <= 0.0:
            self._last_load_imbalance = 1.0
            return 1.0, float(self.expert_bias.abs().max().item())

        avg = resolved.mean()
        avg_val = float(avg.item())
        imbalance = float(resolved.max().item() / avg_val) if avg_val > 0.0 else 1.0
        self._last_load_imbalance = imbalance

        if self.alf_lb_bias_lr > 0.0:
            delta = self.alf_lb_bias_lr * torch.sign(avg - resolved.to(dtype=torch.float32))
            self.expert_bias.add_(delta)
            self.expert_bias.sub_(self.expert_bias.mean())
            self.expert_bias.clamp_(-self.alf_lb_bias_clip, self.alf_lb_bias_clip)

        return imbalance, float(self.expert_bias.abs().max().item())

    def forward(self, x: torch.Tensor, track_aux: bool = True) -> torch.Tensor:
        x_flat = x.reshape(-1, x.size(-1))
        if x_flat.size(0) == 0:
            return x

        router_logits = self.router(x_flat).float()
        scores = torch.sigmoid(router_logits)

        with torch.no_grad():
            choice_scores = scores + self.expert_bias.unsqueeze(0)
            topk_idx = torch.topk(choice_scores, k=self.top_k, dim=-1).indices

        topk_raw = scores.gather(dim=-1, index=topk_idx)
        topk_weights = (
            topk_raw / (topk_raw.sum(dim=-1, keepdim=True) + 1e-9)
        ) * self.routed_scaling_factor

        if self.training and track_aux:
            with torch.no_grad():
                counts = torch.bincount(
                    topk_idx.reshape(-1),
                    minlength=self.num_routed_experts,
                ).to(dtype=self._accum_expert_counts.dtype)
                self._accum_expert_counts.add_(counts)
                mean_c = float(counts.mean().item())
                self._last_load_imbalance = (
                    float(counts.max().item() / mean_c) if mean_c > 0.0 else 1.0
                )

        if self.training and self.compute_z_loss:
            self._last_router_z_loss = torch.logsumexp(router_logits, dim=-1).pow(2).mean()
        else:
            self._last_router_z_loss = None

        if len(self.shared_experts) > 0:
            shared_out = self.shared_experts[0](x_flat)
            for expert in self.shared_experts[1:]:
                shared_out = shared_out + expert(x_flat)
        else:
            shared_out = torch.zeros_like(x_flat)

        routed_out = torch.zeros_like(x_flat)
        for expert_idx, expert in enumerate(self.routed_experts):
            token_idx, slot_idx = torch.where(topk_idx == expert_idx)
            if token_idx.numel() > 0:
                expert_y = expert(x_flat.index_select(0, token_idx))
                w = topk_weights[token_idx, slot_idx].unsqueeze(-1).to(dtype=expert_y.dtype)
                contrib = (expert_y * w).to(dtype=routed_out.dtype)
                routed_out.index_add_(0, token_idx, contrib)

        if self.training and len(self.routed_experts) > 0:
            # Ensure every routed expert parameter receives a valid (zero) gradient under DDP
            # even if zero tokens routed to that expert on the current micro-batch/rank.
            zero_touch = 0.0 * sum(
                p.reshape(-1)[0] for p in self.routed_experts.parameters()
            )
            routed_out = routed_out + zero_touch.to(dtype=routed_out.dtype)

        combined = shared_out.to(dtype=x.dtype) + routed_out.to(dtype=x.dtype)
        return combined.view_as(x)
