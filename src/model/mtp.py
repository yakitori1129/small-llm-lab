from __future__ import annotations

import torch
import torch.nn as nn

from src.model.config import ModelConfig
from src.model.layers import MLP, RMSNorm, TransformerBlock


class MTPHead(nn.Module):
    """Lightweight Multi-Token Prediction head predicting t+2+k using main hidden + next embedding."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.h_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.emb_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.enorm_proj = nn.Linear(2 * config.d_model, config.d_model, bias=False)
        self.block = TransformerBlock(config, mlp_cls=MLP, use_mhc=False)
        self.head_norm = RMSNorm(config.d_model, eps=config.norm_eps)

    def forward(
        self,
        prev_hidden: torch.Tensor,
        next_tok_emb: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        fused = torch.cat((self.h_norm(prev_hidden), self.emb_norm(next_tok_emb)), dim=-1)
        x = self.enorm_proj(fused)
        x = self.block(x, cos, sin, track_aux=False)
        return self.head_norm(x)
