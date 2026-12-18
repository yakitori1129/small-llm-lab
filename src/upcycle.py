from __future__ import annotations

import argparse
import copy
import math
import os
import sys
import uuid
from pathlib import Path
from typing import Any

import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config import find_latest_checkpoint
from src.model import MLP, ModelConfig, MoEMLP, SmallLM
from src.train import strip_orig_mod_prefix


def compute_auto_routed_scale(
    moe_expert_ffn_mult: float,
    num_shared_experts: int,
    moe_top_k: int,
    drop_ratio: float,
) -> float:
    """Compute routed output scale preserving Dense FFN residual variance after Drop-Upcycling.

    When num_shared_experts=1, moe_expert_ffn_mult=0.5, and drop_ratio=0.0: returns 1.0 (exact Dense).
    When drop_ratio=0.3 and moe_top_k=2: accounts for partial decorrelation across dropped weights.
    """
    if moe_expert_ffn_mult <= 0.0:
        raise ValueError(f"moe_expert_ffn_mult must be positive, got {moe_expert_ffn_mult}")
    if moe_top_k < 1:
        raise ValueError(f"moe_top_k must be >= 1, got {moe_top_k}")
    if not 0.0 <= drop_ratio <= 1.0:
        raise ValueError(f"drop_ratio must be in [0.0, 1.0], got {drop_ratio}")

    remaining_mult = max(moe_expert_ffn_mult, 1.0 - float(num_shared_experts) * moe_expert_ffn_mult)
    base_ratio = remaining_mult / float(moe_expert_ffn_mult)
    var_comp = 1.0 / math.sqrt(max(1e-6, (1.0 - drop_ratio) + (drop_ratio / float(moe_top_k))))
    return round(base_ratio * var_comp, 6)


@torch.no_grad()
def _copy_sliced_mlp(
    src_mlp: MLP,
    dst_mlp: MLP,
    start_col: int,
    width: int,
) -> None:
    d_ff = int(src_mlp.gate_proj.weight.size(0))
    indices = torch.arange(start_col, start_col + width, dtype=torch.long) % d_ff
    dst_mlp.gate_proj.weight.copy_(src_mlp.gate_proj.weight.index_select(0, indices))
    dst_mlp.up_proj.weight.copy_(src_mlp.up_proj.weight.index_select(0, indices))
    dst_mlp.down_proj.weight.copy_(src_mlp.down_proj.weight.index_select(1, indices))


@torch.no_grad()
def _apply_drop_reinit_to_expert(
    expert: MLP,
    drop_ratio: float,
    generator: torch.Generator,
) -> int:
    """Re-initialize drop_ratio fraction of SwiGLU channels matching source mean and std."""
    if drop_ratio <= 0.0:
        return 0
    d_e = int(expert.gate_proj.weight.size(0))
    n_drop = min(d_e, max(1, int(round(drop_ratio * float(d_e)))))
    drop_indices = torch.randperm(d_e, generator=generator, device=expert.gate_proj.weight.device)[
        :n_drop
    ]

    for proj_w, dim in (
        (expert.gate_proj.weight, 0),
        (expert.up_proj.weight, 0),
        (expert.down_proj.weight, 1),
    ):
        mean = float(proj_w.float().mean().item())
        std = float(proj_w.float().std(unbiased=False).item())
        if not math.isfinite(std) or std <= 0.0:
            std = 0.02
        if dim == 0:
            noise = (
                torch.randn(
                    (n_drop, proj_w.size(1)),
                    generator=generator,
                    dtype=torch.float32,
                    device=proj_w.device,
                )
                * std
                + mean
            )
            proj_w[drop_indices] = noise.to(dtype=proj_w.dtype)
        else:
            noise = (
                torch.randn(
                    (proj_w.size(0), n_drop),
                    generator=generator,
                    dtype=torch.float32,
                    device=proj_w.device,
                )
                * std
                + mean
            )
            proj_w[:, drop_indices] = noise.to(dtype=proj_w.dtype)

    return n_drop


@torch.no_grad()
def upcycle_dense_to_moe(
    dense_checkpoint: str | Path,
    drop_ratio: float = 0.3,
    moe_start_layer: int = 1,
    num_shared_experts: int = 1,
    num_routed_experts: int = 8,
    moe_top_k: int = 2,
    moe_expert_ffn_mult: float = 0.5,
    routed_scaling_factor: float | str = "auto",
    alf_lb_bias_lr: float = 1e-3,
    alf_lb_bias_clip: float = 16.0,
    router_z_loss_coef: float = 1e-4,
    num_mtp_heads: int = 1,
    mtp_loss_weight: float = 0.3,
    seed: int = 42,
) -> tuple[SmallLM, dict[str, Any]]:
    """Convert a pretrained Dense checkpoint into a Shared-Expert MoE + MTP checkpoint via Drop-Upcycling."""
    if not 0.0 <= drop_ratio <= 1.0:
        raise ValueError(f"drop_ratio must be in [0.0, 1.0], got {drop_ratio}")

    resolved = find_latest_checkpoint(dense_checkpoint)
    if resolved is None:
        raise FileNotFoundError(f"Dense checkpoint not found: {dense_checkpoint}")

    ckpt = torch.load(resolved, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "model_config" not in ckpt or "model_state_dict" not in ckpt:
        raise ValueError(
            f"Checkpoint {resolved} must contain 'model_config' and 'model_state_dict'."
        )

    dense_cfg = ModelConfig.from_dict(ckpt["model_config"])
    if dense_cfg.use_moe:
        raise ValueError(f"Input checkpoint {resolved} is already a MoE model (use_moe=True).")

    dense_model = SmallLM(dense_cfg)
    dense_model.load_state_dict(strip_orig_mod_prefix(ckpt["model_state_dict"]), strict=True)
    dense_model.eval()

    if isinstance(routed_scaling_factor, str):
        if routed_scaling_factor.strip().lower() != "auto":
            resolved_scale = float(routed_scaling_factor)
        else:
            resolved_scale = compute_auto_routed_scale(
                moe_expert_ffn_mult=moe_expert_ffn_mult,
                num_shared_experts=num_shared_experts,
                moe_top_k=moe_top_k,
                drop_ratio=drop_ratio,
            )
    else:
        resolved_scale = float(routed_scaling_factor)

    moe_cfg_dict = dense_cfg.to_dict()
    moe_cfg_dict.update(
        {
            "use_moe": True,
            "moe_start_layer": int(moe_start_layer),
            "num_shared_experts": int(num_shared_experts),
            "num_routed_experts": int(num_routed_experts),
            "moe_top_k": int(moe_top_k),
            "moe_expert_ffn_mult": float(moe_expert_ffn_mult),
            "routed_scaling_factor": float(resolved_scale),
            "alf_lb_bias_lr": float(alf_lb_bias_lr),
            "alf_lb_bias_clip": float(alf_lb_bias_clip),
            "router_z_loss_coef": float(router_z_loss_coef),
            "num_mtp_heads": int(num_mtp_heads),
            "mtp_loss_weight": float(mtp_loss_weight),
        }
    )
    moe_cfg = ModelConfig.from_dict(moe_cfg_dict)
    moe_model = SmallLM(moe_cfg)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    # 1. Exact copy of Embeddings, final norm, and LM Head
    moe_model.tok_embeddings.weight.copy_(dense_model.tok_embeddings.weight)
    moe_model.norm.weight.copy_(dense_model.norm.weight)
    if not moe_cfg.tie_word_embeddings:
        moe_model.lm_head.weight.copy_(dense_model.lm_head.weight)

    router_std = 0.02 / math.sqrt(float(moe_cfg.d_model))
    dropped_channels_per_expert = 0

    # 2. Layer-by-layer transfer / Drop-Upcycling
    for idx in range(moe_cfg.n_layers):
        src_layer = dense_model.layers[idx]
        dst_layer = moe_model.layers[idx]

        dst_layer.attn_norm.weight.copy_(src_layer.attn_norm.weight)
        dst_layer.attn.wq.weight.copy_(src_layer.attn.wq.weight)
        dst_layer.attn.wk.weight.copy_(src_layer.attn.wk.weight)
        dst_layer.attn.wv.weight.copy_(src_layer.attn.wv.weight)
        dst_layer.attn.wo.weight.copy_(src_layer.attn.wo.weight)
        dst_layer.ffn_norm.weight.copy_(src_layer.ffn_norm.weight)

        assert isinstance(src_layer.mlp, MLP)
        if not isinstance(dst_layer.mlp, MoEMLP):
            assert isinstance(dst_layer.mlp, MLP)
            dst_layer.mlp.gate_proj.weight.copy_(src_layer.mlp.gate_proj.weight)
            dst_layer.mlp.up_proj.weight.copy_(src_layer.mlp.up_proj.weight)
            dst_layer.mlp.down_proj.weight.copy_(src_layer.mlp.down_proj.weight)
            continue

        moe_mlp = dst_layer.mlp
        d_ff = int(src_layer.mlp.gate_proj.weight.size(0))
        d_e = moe_mlp.expert_hidden_dim
        num_chunks = max(1, d_ff // d_e) if d_ff >= d_e else 1

        for s_idx, shared_exp in enumerate(moe_mlp.shared_experts):
            chunk_idx = s_idx % num_chunks
            _copy_sliced_mlp(src_layer.mlp, shared_exp, start_col=chunk_idx * d_e, width=d_e)

        if num_chunks > moe_cfg.num_shared_experts:
            routed_chunk_pool = list(range(moe_cfg.num_shared_experts, num_chunks))
        else:
            routed_chunk_pool = [0]

        for r_idx, routed_exp in enumerate(moe_mlp.routed_experts):
            chunk_idx = routed_chunk_pool[r_idx % len(routed_chunk_pool)]
            _copy_sliced_mlp(src_layer.mlp, routed_exp, start_col=chunk_idx * d_e, width=d_e)
            dropped_channels_per_expert = _apply_drop_reinit_to_expert(
                routed_exp,
                drop_ratio=drop_ratio,
                generator=gen,
            )

        moe_mlp.router.weight.normal_(mean=0.0, std=router_std, generator=gen)
        moe_mlp.expert_bias.zero_()

    # 3. Initialize MTP heads from top Dense layer weights for warm start
    if len(moe_model.mtp_heads) > 0:
        top_src = dense_model.layers[-1]
        assert isinstance(top_src.mlp, MLP)
        for head in moe_model.mtp_heads:
            head.h_norm.weight.fill_(1.0)
            head.emb_norm.weight.fill_(1.0)
            head.enorm_proj.weight.normal_(
                mean=0.0, std=0.02 / math.sqrt(2.0), generator=gen
            )
            head.block.attn_norm.weight.copy_(top_src.attn_norm.weight)
            head.block.attn.wq.weight.copy_(top_src.attn.wq.weight)
            head.block.attn.wk.weight.copy_(top_src.attn.wk.weight)
            head.block.attn.wv.weight.copy_(top_src.attn.wv.weight)
            head.block.attn.wo.weight.copy_(top_src.attn.wo.weight)
            head.block.ffn_norm.weight.copy_(top_src.ffn_norm.weight)
            assert isinstance(head.block.mlp, MLP)
            head.block.mlp.gate_proj.weight.copy_(top_src.mlp.gate_proj.weight)
            head.block.mlp.up_proj.weight.copy_(top_src.mlp.up_proj.weight)
            head.block.mlp.down_proj.weight.copy_(top_src.mlp.down_proj.weight)
            head.head_norm.weight.copy_(dense_model.norm.weight)

    dense_params = dense_model.num_parameters(non_embedding=False)
    total_params = moe_model.num_parameters(non_embedding=False)
    active_inf_params = moe_model.num_active_parameters(non_embedding=False, include_mtp=False)
    active_non_emb_params = moe_model.num_active_parameters(non_embedding=True, include_mtp=False)
    active_train_params = moe_model.num_active_parameters(non_embedding=False, include_mtp=True)

    print("================ [upcycle] Dense -> MoE+MTP Drop-Upcycling Summary ================", flush=True)
    print(f"  Source Dense Ckpt    : {resolved} (step={ckpt.get('step', '?')})", flush=True)
    print(
        f"  Dense Params         : {dense_params:,} ({dense_params / 1e6:.2f}M)",
        flush=True,
    )
    print(
        f"  MoE+MTP Total Params : {total_params:,} ({total_params / 1e6:.2f}M)",
        flush=True,
    )
    print(
        f"  Active Params (Inf)  : {active_inf_params:,} ({active_inf_params / 1e6:.2f}M) | "
        f"non-emb={active_non_emb_params:,} ({active_non_emb_params / 1e6:.2f}M)",
        flush=True,
    )
    print(
        f"  Active Params (Train): {active_train_params:,} ({active_train_params / 1e6:.2f}M, incl. {moe_cfg.num_mtp_heads} MTP head)",
        flush=True,
    )
    print(
        f"  MoE Config           : start_layer={moe_cfg.moe_start_layer}/{moe_cfg.n_layers} | "
        f"shared={moe_cfg.num_shared_experts} | routed={moe_cfg.num_routed_experts} (top_k={moe_cfg.moe_top_k}) | "
        f"d_expert={moe_cfg.expert_hidden_dim}",
        flush=True,
    )
    print(
        f"  Drop-Upcycling       : drop_ratio={drop_ratio:.2f} ({dropped_channels_per_expert}/{moe_cfg.expert_hidden_dim} ch/expert) | "
        f"routed_scale={resolved_scale:.4f} | alf_lb_lr={alf_lb_bias_lr} | z_loss={router_z_loss_coef}",
        flush=True,
    )
    print("===================================================================================", flush=True)

    out_cfg = copy.deepcopy(ckpt.get("config", {}))
    out_cfg["model"] = moe_cfg.to_dict()

    payload: dict[str, Any] = {
        "step": 0,
        "tokens_seen": 0,
        "best_val_loss": float("inf"),
        "model_config": moe_cfg.to_dict(),
        "model_state_dict": moe_model.state_dict(),
        "optimizer_state_dict": None,
        "scaler_state_dict": None,
        "config": out_cfg,
        "upcycle_info": {
            "source_checkpoint": str(resolved),
            "source_step": ckpt.get("step"),
            "drop_ratio": float(drop_ratio),
            "routed_scaling_factor": float(resolved_scale),
            "dense_parameters": dense_params,
            "total_parameters": total_params,
            "active_inference_parameters": active_inf_params,
            "active_non_embedding_parameters": active_non_emb_params,
            "active_training_parameters": active_train_params,
        },
    }
    return moe_model, payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert a pretrained Dense SmallLM checkpoint into a Shared-Expert MoE + MTP model via Drop-Upcycling."
    )
    parser.add_argument(
        "--input",
        "--checkpoint",
        dest="input",
        type=str,
        required=True,
        help="Path to Dense checkpoint .pt file or directory.",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output path for the upcycled MoE+MTP checkpoint (.pt).",
    )
    parser.add_argument(
        "--drop-ratio",
        type=float,
        default=0.3,
        help="Fraction of intermediate SwiGLU neurons randomly re-initialized per routed expert (default: 0.3).",
    )
    parser.add_argument("--moe-start-layer", type=int, default=1, help="First Transformer block index converted to MoE.")
    parser.add_argument("--num-shared-experts", type=int, default=1, help="Number of shared experts per MoE layer.")
    parser.add_argument("--num-routed-experts", type=int, default=8, help="Number of routed experts per MoE layer.")
    parser.add_argument("--top-k", type=int, default=2, help="Top-K routed experts active per token.")
    parser.add_argument("--expert-ffn-mult", type=float, default=0.5, help="Expert hidden size multiplier vs Dense FFN.")
    parser.add_argument(
        "--routed-scale",
        type=str,
        default="auto",
        help="Routed output scaling factor (float or 'auto' to match Dense variance).",
    )
    parser.add_argument("--alf-lb-bias-lr", type=float, default=1e-3, help="ALF-LB bias update rate.")
    parser.add_argument("--router-z-loss-coef", type=float, default=1e-4, help="Router Z-loss coefficient.")
    parser.add_argument("--num-mtp-heads", type=int, default=1, help="Number of MTP heads (default: 1).")
    parser.add_argument("--mtp-loss-weight", type=float, default=0.3, help="Weight for MTP auxiliary loss.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for drop re-init & router init.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    _, payload = upcycle_dense_to_moe(
        dense_checkpoint=args.input,
        drop_ratio=args.drop_ratio,
        moe_start_layer=args.moe_start_layer,
        num_shared_experts=args.num_shared_experts,
        num_routed_experts=args.num_routed_experts,
        moe_top_k=args.top_k,
        moe_expert_ffn_mult=args.expert_ffn_mult,
        routed_scaling_factor=args.routed_scale,
        alf_lb_bias_lr=args.alf_lb_bias_lr,
        router_z_loss_coef=args.router_z_loss_coef,
        num_mtp_heads=args.num_mtp_heads,
        mtp_loss_weight=args.mtp_loss_weight,
        seed=args.seed,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.parent / f".{out_path.name}.{uuid.uuid4().hex}.tmp"
    try:
        with tmp_path.open("wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, out_path)
        print(f"[upcycle] Saved MoE+MTP checkpoint -> {out_path}", flush=True)
    finally:
        tmp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
