from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any


@dataclass
class ModelConfig:
    """Configuration for a minimal modern Dense Transformer."""

    vocab_size: int = 50257
    d_model: int = 256
    n_layers: int = 10
    n_heads: int = 4
    n_kv_heads: int | None = 2
    mlp_hidden_dim: int | None = None
    max_seq_len: int = 512
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    dropout: float = 0.0
    tie_word_embeddings: bool = True

    # MoE (fine-grained Shared Expert + ALF-LB + optional Z-loss)
    use_moe: bool = False
    moe_start_layer: int = 1
    num_shared_experts: int = 1
    num_routed_experts: int = 8
    moe_top_k: int = 2
    moe_expert_ffn_mult: float = 0.5
    routed_scaling_factor: float = 1.0
    alf_lb_bias_lr: float = 1e-3
    alf_lb_bias_clip: float = 16.0
    router_z_loss_coef: float = 0.0

    # MTP (Multi-Token Prediction)
    num_mtp_heads: int = 0
    mtp_loss_weight: float = 0.3

    # Gen-2 enhancements (all default False for 100% Gen-1 backward compatibility)
    use_mhc: bool = False
    mhc_num_streams: int = 4
    mhc_sinkhorn_iters: int = 10
    use_qk_norm: bool = False
    use_gated_attention: bool = False

    def __post_init__(self) -> None:
        if self.n_kv_heads is None:
            self.n_kv_heads = self.n_heads
        if self.mlp_hidden_dim is None:
            raw_hidden = int(8 * self.d_model / 3)
            self.mlp_hidden_dim = ((raw_hidden + 63) // 64) * 64

        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {self.vocab_size}")
        if self.d_model <= 0:
            raise ValueError(f"d_model must be positive, got {self.d_model}")
        if self.n_layers <= 0:
            raise ValueError(f"n_layers must be positive, got {self.n_layers}")
        if self.n_heads <= 0:
            raise ValueError(f"n_heads must be positive, got {self.n_heads}")
        if self.n_kv_heads <= 0:
            raise ValueError(f"n_kv_heads must be positive, got {self.n_kv_heads}")
        if self.mlp_hidden_dim <= 0:
            raise ValueError(
                f"mlp_hidden_dim must be positive, got {self.mlp_hidden_dim}"
            )
        if self.max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be positive, got {self.max_seq_len}")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        if self.head_dim % 2 != 0:
            raise ValueError(
                f"head_dim ({self.head_dim}) must be even for RoPE"
            )

        if self.num_mtp_heads < 0:
            raise ValueError(f"num_mtp_heads must be >= 0, got {self.num_mtp_heads}")
        if self.mtp_loss_weight < 0.0:
            raise ValueError(f"mtp_loss_weight must be >= 0, got {self.mtp_loss_weight}")
        if self.router_z_loss_coef < 0.0:
            raise ValueError(f"router_z_loss_coef must be >= 0, got {self.router_z_loss_coef}")

        if self.use_mhc:
            if self.mhc_num_streams < 1:
                raise ValueError(
                    f"mhc_num_streams must be >= 1, got {self.mhc_num_streams}"
                )
            if self.mhc_sinkhorn_iters < 1:
                raise ValueError(
                    f"mhc_sinkhorn_iters must be >= 1, got {self.mhc_sinkhorn_iters}"
                )

        if self.use_moe:
            if not 0 <= self.moe_start_layer <= self.n_layers:
                raise ValueError(
                    f"moe_start_layer ({self.moe_start_layer}) must be in [0, {self.n_layers}]"
                )
            if self.num_shared_experts < 0:
                raise ValueError(
                    f"num_shared_experts must be >= 0, got {self.num_shared_experts}"
                )
            if self.num_routed_experts < 1:
                raise ValueError(
                    f"num_routed_experts must be >= 1, got {self.num_routed_experts}"
                )
            if not 1 <= self.moe_top_k <= self.num_routed_experts:
                raise ValueError(
                    f"moe_top_k ({self.moe_top_k}) must be in [1, {self.num_routed_experts}]"
                )
            if self.moe_expert_ffn_mult <= 0.0:
                raise ValueError(
                    f"moe_expert_ffn_mult must be positive, got {self.moe_expert_ffn_mult}"
                )
            if self.routed_scaling_factor <= 0.0:
                raise ValueError(
                    f"routed_scaling_factor must be positive, got {self.routed_scaling_factor}"
                )
            if self.alf_lb_bias_lr < 0.0:
                raise ValueError(
                    f"alf_lb_bias_lr must be >= 0, got {self.alf_lb_bias_lr}"
                )
            if self.alf_lb_bias_clip <= 0.0:
                raise ValueError(
                    f"alf_lb_bias_clip must be positive, got {self.alf_lb_bias_clip}"
                )

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def expert_hidden_dim(self) -> int:
        assert self.mlp_hidden_dim is not None
        return max(1, int(round(self.mlp_hidden_dim * self.moe_expert_ffn_mult)))

    def is_moe_layer(self, layer_idx: int) -> bool:
        return bool(self.use_moe and layer_idx >= self.moe_start_layer)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelConfig:
        valid_fields = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)
