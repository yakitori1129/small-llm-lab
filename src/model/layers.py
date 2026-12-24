from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.config import ModelConfig
from src.model.mhc import MHCConnection


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization computed in fp32 for AMP stability."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(dtype=x.dtype) * self.weight


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE) with automatic sequence length extension."""

    def __init__(self, head_dim: int, max_seq_len: int = 2048, theta: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
        self.head_dim = head_dim
        self.theta = theta

        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("cos_cached", torch.empty(0), persistent=False)
        self.register_buffer("sin_cached", torch.empty(0), persistent=False)
        self._build_cache(max_seq_len, device=inv_freq.device)

    def _build_cache(self, seq_len: int, device: torch.device) -> None:
        if device.type == "meta":
            return
        inv_freq = self.inv_freq.to(device=device, dtype=torch.float32)
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.cos_cached = emb.cos()
        self.sin_cached = emb.sin()

    def forward(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            self.cos_cached.numel() == 0
            or self.cos_cached.size(0) < seq_len
            or self.cos_cached.device != device
        ):
            self._build_cache(seq_len, device=device)
        return self.cos_cached[:seq_len], self.sin_cached[:seq_len]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary embeddings to query and key tensors of shape (B, H, T, D)."""
    cos_b = cos.unsqueeze(0).unsqueeze(0)
    sin_b = sin.unsqueeze(0).unsqueeze(0)
    q_rot = q.float() * cos_b + _rotate_half(q.float()) * sin_b
    k_rot = k.float() * cos_b + _rotate_half(k.float()) * sin_b
    return q_rot.to(dtype=q.dtype), k_rot.to(dtype=k.dtype)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Expand GQA key/value heads from (B, n_kv_heads, T, D) to (B, n_heads, T, D)."""
    if n_rep == 1:
        return x
    bsz, n_kv_heads, seq_len, head_dim = x.shape
    return (
        x.unsqueeze(2)
        .expand(bsz, n_kv_heads, n_rep, seq_len, head_dim)
        .reshape(bsz, n_kv_heads * n_rep, seq_len, head_dim)
    )


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with GQA, RoPE, optional QK-Norm, Gated Attention, and SDPA."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads if config.n_kv_heads is not None else config.n_heads
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = config.head_dim
        self.dropout = config.dropout
        self.use_qk_norm = bool(config.use_qk_norm)
        self.use_gated_attention = bool(config.use_gated_attention)

        self.wq = nn.Linear(config.d_model, self.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        if self.use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim, eps=config.norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=config.norm_eps)
        if self.use_gated_attention:
            self.attn_gate = nn.Linear(
                config.d_model,
                self.n_heads * self.head_dim,
                bias=True,
            )
            nn.init.constant_(self.attn_gate.bias, 1.0)
        self.wo = nn.Linear(self.n_heads * self.head_dim, config.d_model, bias=False)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.wq(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q, k = apply_rotary_emb(q, k, cos, sin)
        k = repeat_kv(k, self.n_rep)
        v = repeat_kv(v, self.n_rep)

        dropout_p = self.dropout if self.training else 0.0
        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=dropout_p,
            is_causal=True,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        if self.use_gated_attention:
            attn_out = attn_out * torch.sigmoid(self.attn_gate(x))
        return self.resid_dropout(self.wo(attn_out))


class MLP(nn.Module):
    """Independent SwiGLU feed-forward block (swap-ready for MoE experiments)."""

    def __init__(self, config: ModelConfig, hidden_dim: int | None = None) -> None:
        super().__init__()
        resolved_hidden = hidden_dim if hidden_dim is not None else config.mlp_hidden_dim
        if resolved_hidden is None or resolved_hidden <= 0:
            raise ValueError("ModelConfig.mlp_hidden_dim must be resolved and positive")
        self.hidden_dim = int(resolved_hidden)
        self.gate_proj = nn.Linear(config.d_model, self.hidden_dim, bias=False)
        self.up_proj = nn.Linear(config.d_model, self.hidden_dim, bias=False)
        self.down_proj = nn.Linear(self.hidden_dim, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
        return self.dropout(out)


class TransformerBlock(nn.Module):
    """Loosely coupled pre-norm Transformer block for Dense/MoE/mHC designs."""

    def __init__(
        self,
        config: ModelConfig,
        mlp_cls: type[nn.Module] = MLP,
        mlp: nn.Module | None = None,
        use_mhc: bool | None = None,
    ) -> None:
        super().__init__()
        self.use_mhc = bool(config.use_mhc) if use_mhc is None else bool(use_mhc)
        self.attn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.attn = CausalSelfAttention(config)
        self.ffn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.mlp = mlp if mlp is not None else mlp_cls(config)
        if self.use_mhc:
            self.mhc_attn = MHCConnection(
                num_streams=config.mhc_num_streams,
                sinkhorn_iters=config.mhc_sinkhorn_iters,
            )
            self.mhc_ffn = MHCConnection(
                num_streams=config.mhc_num_streams,
                sinkhorn_iters=config.mhc_sinkhorn_iters,
            )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        track_aux: bool = True,
    ) -> torch.Tensor:
        if self.use_mhc:
            attn_in = self.attn_norm(self.mhc_attn.read(x))
            attn_out = self.attn(attn_in, cos, sin)
            x = self.mhc_attn.write(x, attn_out)

            ffn_in = self.ffn_norm(self.mhc_ffn.read(x))
            if getattr(self.mlp, "accepts_track_aux", False):
                ffn_out = self.mlp(ffn_in, track_aux=track_aux)
            else:
                ffn_out = self.mlp(ffn_in)
            x = self.mhc_ffn.write(x, ffn_out)
            return x

        x = x + self.attn(self.attn_norm(x), cos, sin)
        normed = self.ffn_norm(x)
        if getattr(self.mlp, "accepts_track_aux", False):
            ffn_out = self.mlp(normed, track_aux=track_aux)
        else:
            ffn_out = self.mlp(normed)
        x = x + ffn_out
        return x
