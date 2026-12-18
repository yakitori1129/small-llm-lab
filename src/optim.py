from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn


def zeropower_via_newtonschulz5(
    grad: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Approximate matrix orthogonalization via 5-step quintic Newton-Schulz iteration."""
    if grad.ndim != 2:
        raise ValueError(
            f"zeropower_via_newtonschulz5 expects a 2D tensor, got shape {tuple(grad.shape)}"
        )
    if steps <= 0:
        return grad.float()

    a, b, c = (3.4445, -4.7750, 2.0315)
    transposed = grad.size(0) > grad.size(1)

    base = grad.float()
    if transposed:
        base = base.T
    base = base / (base.norm() + eps)

    if grad.is_cuda:
        work_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        work_dtype = torch.float32

    x = base.to(dtype=work_dtype)
    for _ in range(steps):
        gram = x @ x.T
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x

    if not torch.isfinite(x).all():
        x = base
        for _ in range(steps):
            gram = x @ x.T
            poly = b * gram + c * (gram @ gram)
            x = a * x + poly @ x

    if transposed:
        x = x.T
    return x


_ADAMW_ONLY_NAMES = frozenset({"tok_embeddings", "lm_head", "router"})


def is_muon_candidate(name: str, param: nn.Parameter) -> bool:
    """Return True if parameter is a 2D hidden matrix eligible for Muon updates."""
    if not param.requires_grad or param.ndim != 2:
        return False
    parts = set(name.split("."))
    if parts & _ADAMW_ONLY_NAMES:
        return False
    return True


def partition_muon_adamw_parameters(model: nn.Module) -> dict[str, list[nn.Parameter]]:
    """Partition model parameters into Muon 2D matrices, AdamW decay, and AdamW no-decay."""
    seen_ids: set[int] = set()
    muon_params: list[nn.Parameter] = []
    adamw_decay: list[nn.Parameter] = []
    adamw_nodecay: list[nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        pid = id(param)
        if pid in seen_ids:
            continue
        seen_ids.add(pid)

        if is_muon_candidate(name, param):
            muon_params.append(param)
        elif param.ndim >= 2:
            adamw_decay.append(param)
        else:
            adamw_nodecay.append(param)

    return {
        "muon": muon_params,
        "adamw_decay": adamw_decay,
        "adamw_nodecay": adamw_nodecay,
    }


class MuonAdamW(torch.optim.Optimizer):
    """Hybrid optimizer: Newton-Schulz Muon for 2D hidden weights + AdamW for emb/head/router/1D."""

    def __init__(
        self,
        muon_params: list[nn.Parameter],
        adamw_decay_params: list[nn.Parameter],
        adamw_nodecay_params: list[nn.Parameter],
        learning_rate: float = 3e-4,
        muon_lr: float | None = None,
        weight_decay: float = 0.1,
        muon_weight_decay: float | None = None,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        muon_momentum: float = 0.95,
        muon_nesterov: bool = True,
        muon_ns_steps: int = 5,
    ) -> None:
        base_lr = float(learning_rate)
        resolved_muon_lr = float(muon_lr) if muon_lr is not None else base_lr * 5.0
        resolved_muon_wd = (
            float(muon_weight_decay) if muon_weight_decay is not None else float(weight_decay)
        )
        muon_lr_scale = resolved_muon_lr / base_lr if base_lr > 0.0 else 1.0

        param_groups: list[dict[str, Any]] = []
        if muon_params:
            param_groups.append(
                {
                    "params": muon_params,
                    "kind": "muon",
                    "lr": resolved_muon_lr,
                    "lr_scale": muon_lr_scale,
                    "weight_decay": resolved_muon_wd,
                    "momentum": float(muon_momentum),
                    "nesterov": bool(muon_nesterov),
                    "ns_steps": int(muon_ns_steps),
                }
            )
        if adamw_decay_params:
            param_groups.append(
                {
                    "params": adamw_decay_params,
                    "kind": "adamw",
                    "lr": base_lr,
                    "lr_scale": 1.0,
                    "weight_decay": float(weight_decay),
                    "betas": betas,
                    "eps": float(eps),
                }
            )
        if adamw_nodecay_params:
            param_groups.append(
                {
                    "params": adamw_nodecay_params,
                    "kind": "adamw",
                    "lr": base_lr,
                    "lr_scale": 1.0,
                    "weight_decay": 0.0,
                    "betas": betas,
                    "eps": float(eps),
                }
            )

        defaults: dict[str, Any] = {
            "lr": base_lr,
            "lr_scale": 1.0,
            "weight_decay": float(weight_decay),
            "betas": betas,
            "eps": float(eps),
            "momentum": float(muon_momentum),
            "nesterov": bool(muon_nesterov),
            "ns_steps": int(muon_ns_steps),
        }
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        loss: float | None = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            kind = group.get("kind", "adamw")
            lr = float(group["lr"])
            wd = float(group.get("weight_decay", 0.0))

            if kind == "muon":
                momentum = float(group.get("momentum", 0.95))
                nesterov = bool(group.get("nesterov", True))
                ns_steps = int(group.get("ns_steps", 5))

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    grad = p.grad
                    if grad.is_sparse:
                        raise RuntimeError("MuonAdamW does not support sparse gradients.")

                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)

                    buf = state["momentum_buffer"]
                    if buf.dtype != torch.float32:
                        buf = buf.float()
                        state["momentum_buffer"] = buf

                    g_fp32 = grad.float()
                    buf.mul_(momentum).add_(g_fp32)
                    update_in = g_fp32.add(buf, alpha=momentum) if nesterov else buf
                    orth = zeropower_via_newtonschulz5(update_in, steps=ns_steps)

                    # Match AdamW RMS update magnitude for matrices of arbitrary aspect ratio.
                    rms_scale = 0.2 * math.sqrt(float(max(p.size(0), p.size(1))))
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(orth.to(dtype=p.dtype), alpha=-lr * rms_scale)
            else:
                beta1, beta2 = group.get("betas", (0.9, 0.95))
                eps = float(group.get("eps", 1e-8))

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    grad = p.grad
                    if grad.is_sparse:
                        raise RuntimeError("MuonAdamW does not support sparse gradients.")

                    state = self.state[p]
                    if "exp_avg" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)

                    step_val = int(state["step"]) + 1
                    state["step"] = step_val

                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    if exp_avg.dtype != torch.float32:
                        exp_avg = exp_avg.float()
                        state["exp_avg"] = exp_avg
                    if exp_avg_sq.dtype != torch.float32:
                        exp_avg_sq = exp_avg_sq.float()
                        state["exp_avg_sq"] = exp_avg_sq

                    g_fp32 = grad.float()
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)

                    exp_avg.mul_(beta1).add_(g_fp32, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g_fp32, g_fp32, value=1.0 - beta2)

                    bias_correction1 = 1.0 - beta1**step_val
                    bias_correction2 = 1.0 - beta2**step_val
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)
                    step_size = lr / bias_correction1
                    update = (exp_avg / denom) * step_size
                    p.add_((-update).to(dtype=p.dtype))

        return loss


def configure_muon_adamw(
    model: nn.Module,
    learning_rate: float,
    muon_lr: float | None = None,
    weight_decay: float = 0.1,
    muon_weight_decay: float | None = None,
    beta1: float = 0.9,
    beta2: float = 0.95,
    eps: float = 1e-8,
    muon_momentum: float = 0.95,
    muon_nesterov: bool = True,
    muon_ns_steps: int = 5,
) -> MuonAdamW:
    """Create hybrid MuonAdamW optimizer from a SmallLM model."""
    groups = partition_muon_adamw_parameters(model)
    return MuonAdamW(
        muon_params=groups["muon"],
        adamw_decay_params=groups["adamw_decay"],
        adamw_nodecay_params=groups["adamw_nodecay"],
        learning_rate=learning_rate,
        muon_lr=muon_lr,
        weight_decay=weight_decay,
        muon_weight_decay=muon_weight_decay,
        betas=(beta1, beta2),
        eps=eps,
        muon_momentum=muon_momentum,
        muon_nesterov=muon_nesterov,
        muon_ns_steps=muon_ns_steps,
    )
