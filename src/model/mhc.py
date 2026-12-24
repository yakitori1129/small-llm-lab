from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinkhorn_knopp_doubly_stochastic(
    log_alpha: torch.Tensor,
    num_iters: int = 10,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Project a square matrix onto the Birkhoff polytope via differentiable fp32 Sinkhorn-Knopp.

    Always executes in ``float32`` for numerical stability under ``bf16`` / ``fp16`` AMP and XLA.
    """
    if log_alpha.ndim < 2 or log_alpha.size(-1) != log_alpha.size(-2):
        raise ValueError(
            f"sinkhorn_knopp_doubly_stochastic expects a square matrix (..., N, N), "
            f"got shape {tuple(log_alpha.shape)}"
        )
    if num_iters < 1:
        raise ValueError(f"num_iters must be >= 1, got {num_iters}")

    x = log_alpha.float()
    x = x - x.amax(dim=-1, keepdim=True)
    p = torch.exp(x).clamp_min(eps)
    for _ in range(num_iters):
        p = p / (p.sum(dim=-1, keepdim=True) + eps)
        p = p / (p.sum(dim=-2, keepdim=True) + eps)
    return p


class MHCConnection(nn.Module):
    """Manifold-Constrained Hyper-Connection (DeepSeek arXiv:2512.24880).

    Maintains ``num_streams`` parallel residual streams with:
    - ``H_pre``: convex read weights (``softmax``) aggregating streams into a sub-layer input
    - ``H_post``: non-negative write weights (``2 * sigmoid``) scattering sub-layer output back
    - ``H_res``: doubly stochastic mixing matrix on the Birkhoff polytope (Sinkhorn-Knopp)

    Initialized close to the identity residual map (uniform read, unit write, near-identity
    ``H_res``) so step 0 behaves cleanly like a standard Pre-Norm residual block without explosion.
    """

    def __init__(
        self,
        num_streams: int = 4,
        sinkhorn_iters: int = 10,
        init_diag_logit: float = 4.0,
    ) -> None:
        super().__init__()
        if num_streams < 1:
            raise ValueError(f"num_streams must be >= 1, got {num_streams}")
        if sinkhorn_iters < 1:
            raise ValueError(f"sinkhorn_iters must be >= 1, got {sinkhorn_iters}")

        self.num_streams = int(num_streams)
        self.sinkhorn_iters = int(sinkhorn_iters)

        # Using raw nn.Parameter (not nn.Linear) avoids SmallLM._init_weights overwriting init.
        self.h_pre_logits = nn.Parameter(torch.zeros(self.num_streams, dtype=torch.float32))
        self.h_post_logits = nn.Parameter(torch.zeros(self.num_streams, dtype=torch.float32))
        init_res = torch.eye(self.num_streams, dtype=torch.float32) * float(init_diag_logit)
        self.h_res_logits = nn.Parameter(init_res)

    def get_matrices(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(H_pre, H_post, H_res)`` in float32."""
        h_pre = F.softmax(self.h_pre_logits.float(), dim=0)
        h_post = 2.0 * torch.sigmoid(self.h_post_logits.float())
        h_res = sinkhorn_knopp_doubly_stochastic(
            self.h_res_logits,
            num_iters=self.sinkhorn_iters,
        )
        return h_pre, h_post, h_res

    def read(self, streams: torch.Tensor) -> torch.Tensor:
        """Aggregate ``(B, T, N, D)`` streams into a single ``(B, T, D)`` sub-layer input."""
        h_pre = F.softmax(self.h_pre_logits.float(), dim=0).to(dtype=streams.dtype)
        return (streams * h_pre.view(1, 1, self.num_streams, 1)).sum(dim=2)

    def write(self, streams: torch.Tensor, sublayer_out: torch.Tensor) -> torch.Tensor:
        """Mix streams via doubly stochastic ``H_res`` and add ``H_post``-weighted sub-layer output."""
        h_post = (2.0 * torch.sigmoid(self.h_post_logits.float())).to(dtype=streams.dtype)
        h_res = sinkhorn_knopp_doubly_stochastic(
            self.h_res_logits,
            num_iters=self.sinkhorn_iters,
        ).to(dtype=streams.dtype)
        mixed = torch.matmul(h_res, streams)
        post_term = sublayer_out.unsqueeze(2) * h_post.view(1, 1, self.num_streams, 1)
        return mixed + post_term


class MHCStreamMerge(nn.Module):
    """Collapse ``(B, T, N, D)`` mHC residual streams into ``(B, T, D)`` before final norm."""

    def __init__(self, num_streams: int = 4) -> None:
        super().__init__()
        if num_streams < 1:
            raise ValueError(f"num_streams must be >= 1, got {num_streams}")
        self.num_streams = int(num_streams)
        self.merge_logits = nn.Parameter(torch.zeros(self.num_streams, dtype=torch.float32))

    def get_weights(self) -> torch.Tensor:
        return F.softmax(self.merge_logits.float(), dim=0)

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        weights = self.get_weights().to(dtype=streams.dtype)
        return (streams * weights.view(1, 1, self.num_streams, 1)).sum(dim=2)
