from __future__ import annotations

import argparse
import inspect
import math
import os
import pickle
import random
import re
import signal
import sys
import threading
import time
import uuid
import warnings
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config import apply_overrides, list_checkpoint_candidates, load_yaml_config
from src.dataset import build_dataloader, load_meta
from src.gpu_autotune import (
    T4AbortError,
    autotune_for_gpu,
    detect_gpu_spec,
    format_autotune_summary,
)
from src.model import ModelConfig, SmallLM

_STEP_CKPT_RE = re.compile(r"^step_(\d+)\.pt$")


class _SigtermInterrupt(BaseException):
    """Internal exception raised when SIGTERM is received during training."""


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device_and_dtype(
    device_str: str,
    dtype_str: str,
) -> tuple[torch.device, torch.dtype, bool]:
    """Resolve torch.device, AMP dtype, and whether AMP autocast should be active."""
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested, but torch.cuda.is_available() is False.")

    normalized = dtype_str.lower()
    dtype_map = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    if normalized not in dtype_map:
        raise ValueError(f"Unsupported dtype '{dtype_str}'. Choose bf16, fp16, or fp32.")
    amp_dtype = dtype_map[normalized]

    if device.type == "cpu":
        if amp_dtype == torch.float16:
            warnings.warn(
                "fp16 is not reliably supported on CPU; falling back to fp32.",
                RuntimeWarning,
                stacklevel=2,
            )
            return device, torch.float32, False
        return device, amp_dtype, amp_dtype == torch.bfloat16

    if device.type == "cuda" and amp_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        warnings.warn(
            "CUDA device does not support bf16; falling back to fp16.",
            RuntimeWarning,
            stacklevel=2,
        )
        amp_dtype = torch.float16

    use_amp = amp_dtype in (torch.bfloat16, torch.float16)
    return device, amp_dtype, use_amp


def _make_grad_scaler(device: torch.device, amp_dtype: torch.dtype) -> Any:
    enabled = device.type == "cuda" and amp_dtype == torch.float16
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler(device.type, enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def get_lr(
    step: int,
    learning_rate: float,
    min_lr: float,
    warmup_steps: int,
    max_steps: int,
) -> float:
    """Linear warmup followed by cosine decay down to min_lr."""
    if warmup_steps > 0 and step < warmup_steps:
        return learning_rate * float(step + 1) / float(warmup_steps)
    if step >= max_steps:
        return min_lr
    decay_steps = max(1, max_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(decay_steps)))
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (learning_rate - min_lr)


def resolve_max_steps(train_cfg: dict[str, Any], tokens_per_step: int) -> int:
    """Resolve optimization step budget from explicit max_steps or target_tokens."""
    if train_cfg.get("max_steps") is not None:
        return int(train_cfg["max_steps"])
    if train_cfg.get("target_tokens") is not None:
        if tokens_per_step <= 0:
            raise ValueError(f"tokens_per_step must be positive, got {tokens_per_step}")
        return max(1, math.ceil(int(train_cfg["target_tokens"]) / tokens_per_step))
    return 1000


def configure_optimizer(
    model: SmallLM,
    learning_rate: float,
    weight_decay: float,
    beta1: float,
    beta2: float,
    device_type: str,
    use_fused: bool | None = None,
) -> torch.optim.Optimizer:
    """Create AdamW optimizer with weight decay applied only to 2D+ tensors."""
    seen_ids: set[int] = set()
    decay_params: list[torch.nn.Parameter] = []
    nodecay_params: list[torch.nn.Parameter] = []

    for param in model.parameters():
        if not param.requires_grad:
            continue
        pid = id(param)
        if pid in seen_ids:
            continue
        seen_ids.add(pid)
        if param.dim() >= 2:
            decay_params.append(param)
        else:
            nodecay_params.append(param)

    optim_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]

    extra_args: dict[str, Any] = {}
    if device_type == "cuda":
        fused_supported = "fused" in inspect.signature(torch.optim.AdamW).parameters
        should_fuse = (
            fused_supported if use_fused is None else (fused_supported and bool(use_fused))
        )
        if should_fuse:
            extra_args["fused"] = True

    return torch.optim.AdamW(
        optim_groups,
        lr=learning_rate,
        betas=(beta1, beta2),
        **extra_args,
    )


def strip_orig_mod_prefix(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Strip `_orig_mod.` prefix added by torch.compile if present."""
    prefix = "_orig_mod."
    if not any(k.startswith(prefix) for k in state_dict):
        return state_dict
    return {
        (k[len(prefix) :] if k.startswith(prefix) else k): v
        for k, v in state_dict.items()
    }


def _copy_file_verified_fsync(
    src: Path,
    dst: Path,
    chunk_bytes: int = 8 * 1024 * 1024,
) -> None:
    """Stream src -> dst with flush, fsync, and exact byte-size verification."""
    expected_size = src.stat().st_size
    with src.open("rb") as src_f, dst.open("wb") as dst_f:
        while True:
            buf = src_f.read(chunk_bytes)
            if not buf:
                break
            dst_f.write(buf)
        dst_f.flush()
        os.fsync(dst_f.fileno())

    actual_size = dst.stat().st_size
    if actual_size != expected_size:
        dst.unlink(missing_ok=True)
        raise OSError(
            f"Checkpoint copy size mismatch for {dst}: "
            f"expected {expected_size} bytes, got {actual_size} bytes."
        )


def _fsync_directory(directory: Path) -> None:
    try:
        dir_fd = os.open(str(directory), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


def save_checkpoint(
    checkpoint_dir: str | Path,
    step: int,
    tokens_seen: int,
    raw_model: SmallLM,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    config: dict[str, Any],
    keep_last: int = 3,
    best_val_loss: float = float("inf"),
    staging_dir: str | Path | None = "/tmp/small_llm_ckpt",
    save_step_copy: bool = True,
) -> Path:
    """Safely stage checkpoint locally, verify+fsync copy to target, and rotate latest->prev."""
    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    stage_root = Path(staging_dir) if staging_dir else ckpt_dir
    stage_root.mkdir(parents=True, exist_ok=True)

    payload = {
        "step": step,
        "tokens_seen": tokens_seen,
        "best_val_loss": float(best_val_loss),
        "model_config": raw_model.config.to_dict(),
        "model_state_dict": raw_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler.is_enabled() else None,
        "config": config,
        "rng_state": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            ),
        },
    }

    staged_path = stage_root / f".ckpt_stage_{step:07d}_{uuid.uuid4().hex}.pt.tmp"
    latest_path = ckpt_dir / "latest.pt"
    prev_path = ckpt_dir / "prev.pt"
    tmp_latest_path = ckpt_dir / "latest.pt.tmp"

    try:
        with staged_path.open("wb") as stage_f:
            torch.save(payload, stage_f)
            stage_f.flush()
            os.fsync(stage_f.fileno())

        _copy_file_verified_fsync(staged_path, tmp_latest_path)
        if latest_path.is_file():
            os.replace(latest_path, prev_path)
        os.replace(tmp_latest_path, latest_path)
        _fsync_directory(ckpt_dir)

        if not save_step_copy:
            return latest_path

        step_path = ckpt_dir / f"step_{step:07d}.pt"
        tmp_step_path = ckpt_dir / f".step_{step:07d}.pt.tmp"
        _copy_file_verified_fsync(staged_path, tmp_step_path)
        os.replace(tmp_step_path, step_path)
        _fsync_directory(ckpt_dir)

        if keep_last > 0:
            step_files: list[tuple[int, Path]] = []
            for candidate in ckpt_dir.iterdir():
                if not candidate.is_file():
                    continue
                match = _STEP_CKPT_RE.match(candidate.name)
                if match:
                    step_files.append((int(match.group(1)), candidate))
            step_files.sort(key=lambda item: item[0])
            for _, old_path in step_files[:-keep_last]:
                old_path.unlink(missing_ok=True)

        return step_path
    finally:
        staged_path.unlink(missing_ok=True)


def _restore_from_checkpoint_dict(
    ckpt: Any,
    raw_model: SmallLM,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    device: torch.device,
) -> dict[str, Any]:
    if not isinstance(ckpt, dict):
        raise ValueError(f"Checkpoint payload must be a dict, got {type(ckpt).__name__}")
    for req_key in ("step", "model_state_dict", "optimizer_state_dict"):
        if req_key not in ckpt:
            raise KeyError(f"Checkpoint missing required key '{req_key}'")

    target_fused_flags = [
        ("fused" in group, group.get("fused")) for group in optimizer.param_groups
    ]
    state_dict = strip_orig_mod_prefix(ckpt["model_state_dict"])
    raw_model.load_state_dict(state_dict)
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    for group, (had_fused, target_fused) in zip(
        optimizer.param_groups, target_fused_flags
    ):
        if had_fused:
            group["fused"] = target_fused
        else:
            group.pop("fused", None)

    scaler_state = ckpt.get("scaler_state_dict")
    if scaler.is_enabled() and scaler_state is not None:
        scaler.load_state_dict(scaler_state)

    rng_state = ckpt.get("rng_state")
    if isinstance(rng_state, dict):
        if rng_state.get("python") is not None:
            random.setstate(rng_state["python"])
        if rng_state.get("numpy") is not None:
            np.random.set_state(rng_state["numpy"])
        if rng_state.get("torch_cpu") is not None:
            cpu_state = rng_state["torch_cpu"]
            if hasattr(cpu_state, "cpu"):
                cpu_state = cpu_state.cpu()
            torch.set_rng_state(cpu_state)
        cuda_states = rng_state.get("torch_cuda")
        if (
            device.type == "cuda"
            and torch.cuda.is_available()
            and cuda_states is not None
            and len(cuda_states) == torch.cuda.device_count()
        ):
            torch.cuda.set_rng_state_all(
                [s.cpu() if hasattr(s, "cpu") else s for s in cuda_states]
            )

    return {
        "step": int(ckpt["step"]),
        "tokens_seen": int(ckpt.get("tokens_seen", 0)),
        "best_val_loss": float(ckpt.get("best_val_loss", float("inf"))),
    }


def load_checkpoint(
    ckpt_path: str | Path,
    raw_model: SmallLM,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    device: torch.device,
) -> tuple[int, int]:
    """Restore model, optimizer, scaler, step, tokens_seen, and RNG states."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    restored = _restore_from_checkpoint_dict(
        ckpt,
        raw_model=raw_model,
        optimizer=optimizer,
        scaler=scaler,
        device=device,
    )
    return restored["step"], restored["tokens_seen"]


def load_checkpoint_with_fallback(
    checkpoint_dir: str | Path,
    raw_model: SmallLM,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    device: torch.device,
) -> dict[str, Any] | None:
    """Try loading latest.pt, automatically falling back to prev.pt / step_*.pt on corruption."""
    candidates = list_checkpoint_candidates(checkpoint_dir)
    if not candidates:
        return None

    errors: list[tuple[Path, Exception]] = []
    for candidate in candidates:
        try:
            ckpt = torch.load(candidate, map_location=device, weights_only=False)
            restored = _restore_from_checkpoint_dict(
                ckpt,
                raw_model=raw_model,
                optimizer=optimizer,
                scaler=scaler,
                device=device,
            )
            restored["path"] = candidate
            return restored
        except (
            OSError,
            EOFError,
            RuntimeError,
            ValueError,
            KeyError,
            pickle.UnpicklingError,
            zipfile.BadZipFile,
        ) as exc:
            errors.append((candidate, exc))
            print(
                f"[ckpt] Warning: failed to load {candidate} ({type(exc).__name__}: {exc}); "
                "trying fallback checkpoint..."
            )

    details = "; ".join(f"{p.name}: {e}" for p, e in errors)
    raise RuntimeError(
        f"All checkpoint candidates in {checkpoint_dir} failed to load: {details}"
    )


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    val_loader: torch.utils.data.DataLoader[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    eval_steps: int,
) -> float:
    """Compute average validation loss over up to eval_steps batches."""
    was_training = model.training
    model.eval()
    losses: list[float] = []
    try:
        for batch_idx, (x, y) in enumerate(val_loader):
            if batch_idx >= eval_steps:
                break
            x = x.to(device, non_blocking=(device.type == "cuda"))
            y = y.to(device, non_blocking=(device.type == "cuda"))
            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=use_amp,
            ):
                _, loss = model(x, y)
            if loss is not None:
                losses.append(float(loss.item()))
    finally:
        if was_training:
            model.train()

    if not losses:
        return float("nan")
    return sum(losses) / len(losses)


def _encode_prompt(tokenizer: Any, prompt: str) -> list[int]:
    encode_fn = tokenizer.encode
    try:
        sig = inspect.signature(encode_fn)
        if "add_special_tokens" in sig.parameters:
            ids = list(encode_fn(prompt, add_special_tokens=False))
        else:
            ids = list(encode_fn(prompt))
    except (TypeError, ValueError):
        ids = list(encode_fn(prompt))

    if not ids:
        eos_id = getattr(tokenizer, "eos_token_id", None)
        ids = [int(eos_id) if eos_id is not None else 0]
    return [int(i) for i in ids]


def _load_tokenizer(tokenizer_name: str) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(tokenizer_name)


@torch.no_grad()
def run_sample_generation(
    raw_model: SmallLM,
    tokenizer: Any,
    sampling_cfg: dict[str, Any],
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    step: int,
) -> None:
    """Generate and print sample completions for prompts defined in config."""
    prompts = sampling_cfg.get("prompts") or []
    if not prompts:
        return

    max_new_tokens = int(sampling_cfg.get("max_new_tokens", 64))
    temperature = float(sampling_cfg.get("temperature", 0.8))
    top_k = sampling_cfg.get("top_k", 50)
    top_p = sampling_cfg.get("top_p", 0.95)
    eos_token_id = getattr(tokenizer, "eos_token_id", None)

    print(f"\n--- Sample Generation @ step {step} ---")
    for prompt in prompts:
        prompt_ids = _encode_prompt(tokenizer, str(prompt))
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        with torch.amp.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=use_amp,
        ):
            output_ids = raw_model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=int(top_k) if top_k is not None else None,
                top_p=float(top_p) if top_p is not None else None,
                eos_token_id=eos_token_id,
            )
        text = tokenizer.decode(output_ids[0].tolist(), skip_special_tokens=True)
        print(f"[Prompt] {prompt!r}\n[Output] {text}\n")


def train(config: dict[str, Any], tokenizer: Any | None = None) -> dict[str, Any]:
    """Run training from a configuration dictionary and return summary metrics."""
    seed = int(config.get("seed", 42))
    set_seed(seed)

    data_cfg = dict(config.get("data", {}))
    model_cfg_dict = dict(config.get("model", {}))
    train_cfg = dict(config.get("train", {}))
    sampling_cfg = dict(config.get("sampling", {}))

    data_dir = Path(data_cfg["data_dir"])
    meta = load_meta(data_dir)
    meta_vocab_size = int(meta["vocab_size"])

    if model_cfg_dict.get("vocab_size") is None:
        model_cfg_dict["vocab_size"] = meta_vocab_size
    elif int(model_cfg_dict["vocab_size"]) < meta_vocab_size:
        raise ValueError(
            f"model.vocab_size ({model_cfg_dict['vocab_size']}) is smaller than "
            f"dataset vocab_size ({meta_vocab_size}) in meta.json."
        )

    model_cfg = ModelConfig.from_dict(model_cfg_dict)

    device_str = str(train_cfg.get("device", "auto"))
    dtype_str = str(train_cfg.get("dtype", "bf16"))
    grad_checkpointing = bool(train_cfg.get("grad_checkpointing", False))
    micro_batch_size = int(train_cfg.get("micro_batch_size", 16))
    grad_accum_steps = int(train_cfg.get("grad_accum_steps", 1))
    use_compile = bool(train_cfg.get("compile", False))
    auto_gpu = bool(train_cfg.get("auto_gpu", False))
    abort_on_t4 = bool(train_cfg.get("abort_on_t4", True))
    use_fused_adamw: bool | None = None
    use_tf32: bool | None = None
    autotune_summary: str | None = None

    if auto_gpu and (device_str == "auto" or device_str.startswith("cuda")):
        probe_dev: torch.device | int = (
            0 if device_str == "auto" else torch.device(device_str)
        )
        gpu_spec = detect_gpu_spec(probe_dev)
        if gpu_spec is not None:
            effective_batch_sequences = micro_batch_size * grad_accum_steps
            tune = autotune_for_gpu(
                gpu_spec,
                effective_batch_sequences=effective_batch_sequences,
                max_seq_len=model_cfg.max_seq_len,
                abort_on_t4=abort_on_t4,
            )
            dtype_str = tune.dtype
            use_tf32 = tune.tf32
            use_fused_adamw = tune.fused_adamw
            use_compile = tune.compile
            micro_batch_size = tune.micro_batch_size
            grad_accum_steps = tune.grad_accum_steps
            grad_checkpointing = tune.grad_checkpointing
            autotune_summary = format_autotune_summary(tune, model_cfg.max_seq_len)

    device, amp_dtype, use_amp = resolve_device_and_dtype(device_str, dtype_str)
    if device.type == "cuda":
        tf32_enabled = True if use_tf32 is None else bool(use_tf32)
        torch.backends.cuda.matmul.allow_tf32 = tf32_enabled
        torch.backends.cudnn.allow_tf32 = tf32_enabled

    if autotune_summary is not None:
        print(autotune_summary)

    raw_model = SmallLM(model_cfg)
    raw_model.set_gradient_checkpointing(grad_checkpointing)
    raw_model.to(device)

    tokens_per_step = micro_batch_size * grad_accum_steps * model_cfg.max_seq_len
    max_steps = resolve_max_steps(train_cfg, tokens_per_step)
    learning_rate = float(train_cfg.get("learning_rate", 3e-4))
    min_lr = float(train_cfg.get("min_lr", 3e-5))
    warmup_steps = int(train_cfg.get("warmup_steps", 100))
    weight_decay = float(train_cfg.get("weight_decay", 0.1))
    beta1 = float(train_cfg.get("beta1", 0.9))
    beta2 = float(train_cfg.get("beta2", 0.95))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    num_workers = int(train_cfg.get("num_workers", 0))
    log_interval = int(train_cfg.get("log_interval", 10))
    eval_interval = int(train_cfg.get("eval_interval", 200))
    eval_steps = int(train_cfg.get("eval_steps", 20))
    sample_interval = int(train_cfg.get("sample_interval", 200))
    save_interval = int(train_cfg.get("save_interval", 500))
    raw_save_minutes = train_cfg.get("save_interval_minutes", 5.0)
    save_interval_minutes = (
        float(raw_save_minutes) if raw_save_minutes is not None else 0.0
    )
    save_interval_seconds = max(0.0, save_interval_minutes * 60.0)
    staging_dir = train_cfg.get("local_ckpt_staging_dir", "/tmp/small_llm_ckpt")
    keep_last = int(train_cfg.get("keep_last_checkpoints", 3))
    checkpoint_dir = Path(train_cfg.get("checkpoint_dir", "checkpoints/run"))
    auto_resume = bool(train_cfg.get("auto_resume", True))

    dtype_name = str(meta["dtype"])
    pin_memory = device.type == "cuda"
    train_loader = build_dataloader(
        bin_path=data_dir / "train.bin",
        dtype=dtype_name,
        seq_len=model_cfg.max_seq_len,
        batch_size=micro_batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
    if len(train_loader) == 0:
        raise RuntimeError("train_loader has 0 batches. Check dataset size and batch_size.")

    val_loader = None
    val_bin_path = data_dir / "val.bin"
    if val_bin_path.is_file():
        val_tokens_on_disk = val_bin_path.stat().st_size // np.dtype(dtype_name).itemsize
        if val_tokens_on_disk >= model_cfg.max_seq_len + 1:
            val_loader = build_dataloader(
                bin_path=val_bin_path,
                dtype=dtype_name,
                seq_len=model_cfg.max_seq_len,
                batch_size=micro_batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=pin_memory,
                drop_last=False,
            )

    optimizer = configure_optimizer(
        raw_model,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        beta1=beta1,
        beta2=beta2,
        device_type=device.type,
        use_fused=use_fused_adamw,
    )
    scaler = _make_grad_scaler(device, amp_dtype)

    start_step = 0
    tokens_seen = 0
    best_val_loss = float("inf")
    if auto_resume:
        restored = load_checkpoint_with_fallback(
            checkpoint_dir,
            raw_model=raw_model,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
        )
        if restored is not None:
            start_step = int(restored["step"])
            tokens_seen = int(restored["tokens_seen"])
            best_val_loss = float(restored["best_val_loss"])
            print(
                f"[train] Resumed from {restored['path']} at step={start_step}, "
                f"tokens_seen={tokens_seen:,}, best_val_loss={best_val_loss:.4f}"
            )

    model: torch.nn.Module = raw_model
    if use_compile:
        print("[train] Compiling model with torch.compile...")
        model = torch.compile(raw_model)

    total_params = raw_model.num_parameters(non_embedding=False)
    non_emb_params = raw_model.num_parameters(non_embedding=True)
    est_steps_per_epoch = max(1, len(train_loader) // grad_accum_steps)
    planned_total_tokens = max_steps * tokens_per_step

    print(
        f"[train] device={device} | amp_dtype={amp_dtype} | compile={use_compile} | "
        f"grad_ckpt={grad_checkpointing} | micro_batch={micro_batch_size} | "
        f"grad_accum={grad_accum_steps}"
    )
    print(
        f"[train] params={total_params:,} ({total_params / 1e6:.2f}M) | "
        f"non_emb={non_emb_params:,} ({non_emb_params / 1e6:.2f}M) | "
        f"vocab={model_cfg.vocab_size}"
    )
    print(
        f"[train] train_tokens={int(meta['train_tokens']):,} | "
        f"val_tokens={int(meta.get('val_tokens', 0)):,} | "
        f"tokens/step={tokens_per_step:,} | est_steps/epoch={est_steps_per_epoch:,} | "
        f"max_steps={max_steps:,} (planned_tokens={planned_total_tokens:,})"
    )

    if sample_interval > 0 and tokenizer is None and (sampling_cfg.get("prompts") or []):
        tok_name = data_cfg.get("tokenizer_name") or meta.get("tokenizer_name")
        if tok_name:
            tokenizer = _load_tokenizer(str(tok_name))

    model.train()
    train_iter = iter(train_loader)
    step = start_step
    last_loss = float("nan")
    last_val_loss = float("nan")
    saved_ckpt_path: Path | None = None
    last_saved_step = start_step if start_step > 0 else -1

    window_start = time.perf_counter()
    window_tokens = 0
    window_steps = 0
    last_save_time = time.monotonic()

    prev_sigterm_handler = None
    installed_sigterm = False
    if (
        threading.current_thread() is threading.main_thread()
        and hasattr(signal, "SIGTERM")
    ):
        prev_sigterm_handler = signal.getsignal(signal.SIGTERM)

        def _handle_sigterm(signum: int, frame: Any) -> None:
            del signum, frame
            raise _SigtermInterrupt("SIGTERM received during training")

        signal.signal(signal.SIGTERM, _handle_sigterm)
        installed_sigterm = True

    try:
        while step < max_steps:
            lr = get_lr(step, learning_rate, min_lr, warmup_steps, max_steps)
            for group in optimizer.param_groups:
                group["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            loss_accum = 0.0

            for _ in range(grad_accum_steps):
                try:
                    x, y = next(train_iter)
                except StopIteration:
                    train_iter = iter(train_loader)
                    x, y = next(train_iter)

                x = x.to(device, non_blocking=(device.type == "cuda"))
                y = y.to(device, non_blocking=(device.type == "cuda"))

                with torch.amp.autocast(
                    device_type=device.type,
                    dtype=amp_dtype,
                    enabled=use_amp,
                ):
                    _, loss = model(x, y)
                    if loss is None:
                        raise RuntimeError("Model returned None loss when targets were provided.")
                    scaled_loss = loss / grad_accum_steps

                loss_accum += float(loss.detach().item()) / grad_accum_steps
                scaler.scale(scaled_loss).backward()

            scaler.unscale_(optimizer)
            if grad_clip > 0.0:
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(raw_model.parameters(), grad_clip)
                )
            else:
                grad_norm = 0.0

            scaler.step(optimizer)
            scaler.update()

            step += 1
            tokens_seen += tokens_per_step
            window_tokens += tokens_per_step
            window_steps += 1
            last_loss = loss_accum

            if log_interval > 0 and (step % log_interval == 0 or step == max_steps):
                elapsed = max(1e-6, time.perf_counter() - window_start)
                tok_per_sec = window_tokens / elapsed
                ms_per_step = (elapsed / window_steps) * 1000.0
                print(
                    f"step {step:>6d}/{max_steps} | loss {last_loss:.4f} | "
                    f"lr {lr:.2e} | grad_norm {grad_norm:.3f} | "
                    f"{tok_per_sec:,.0f} tok/s | {ms_per_step:.1f} ms/step"
                )
                window_start = time.perf_counter()
                window_tokens = 0
                window_steps = 0

            if val_loader is not None and eval_interval > 0 and (
                step % eval_interval == 0 or step == max_steps
            ):
                last_val_loss = evaluate(
                    model,
                    val_loader,
                    device=device,
                    amp_dtype=amp_dtype,
                    use_amp=use_amp,
                    eval_steps=eval_steps,
                )
                if not math.isnan(last_val_loss):
                    best_val_loss = min(best_val_loss, last_val_loss)
                ppl = math.exp(min(20.0, last_val_loss)) if not math.isnan(last_val_loss) else float("nan")
                print(f"[eval] step {step:>6d} | val_loss {last_val_loss:.4f} | ppl {ppl:.2f}")

            if (
                tokenizer is not None
                and sample_interval > 0
                and (step % sample_interval == 0 or step == max_steps)
            ):
                run_sample_generation(
                    raw_model,
                    tokenizer=tokenizer,
                    sampling_cfg=sampling_cfg,
                    device=device,
                    amp_dtype=amp_dtype,
                    use_amp=use_amp,
                    step=step,
                )

            should_save_step = save_interval > 0 and step % save_interval == 0
            should_save_time = (
                save_interval_seconds > 0.0
                and (time.monotonic() - last_save_time) >= save_interval_seconds
            )
            if should_save_step or should_save_time:
                saved_ckpt_path = save_checkpoint(
                    checkpoint_dir=checkpoint_dir,
                    step=step,
                    tokens_seen=tokens_seen,
                    raw_model=raw_model,
                    optimizer=optimizer,
                    scaler=scaler,
                    config=config,
                    keep_last=keep_last,
                    best_val_loss=best_val_loss,
                    staging_dir=staging_dir,
                    save_step_copy=should_save_step,
                )
                last_saved_step = step
                last_save_time = time.monotonic()
                reason = "step" if should_save_step else f"{save_interval_minutes:.1f}m timer"
                print(f"[ckpt] Saved {saved_ckpt_path} ({reason})")
    except (KeyboardInterrupt, _SigtermInterrupt) as exc:
        signal_name = "SIGTERM" if isinstance(exc, _SigtermInterrupt) else "KeyboardInterrupt"
        print(f"\n[ckpt] {signal_name} caught at step={step}. Saving emergency checkpoint...")
        if step > start_step and last_saved_step != step:
            saved_ckpt_path = save_checkpoint(
                checkpoint_dir=checkpoint_dir,
                step=step,
                tokens_seen=tokens_seen,
                raw_model=raw_model,
                optimizer=optimizer,
                scaler=scaler,
                config=config,
                keep_last=keep_last,
                best_val_loss=best_val_loss,
                staging_dir=staging_dir,
                save_step_copy=False,
            )
            print(f"[ckpt] Emergency checkpoint saved to {saved_ckpt_path}")
        else:
            print("[ckpt] No new completed steps since last checkpoint; skipping emergency save.")
        raise
    finally:
        if installed_sigterm and prev_sigterm_handler is not None:
            signal.signal(signal.SIGTERM, prev_sigterm_handler)

    if step > start_step and last_saved_step != step:
        saved_ckpt_path = save_checkpoint(
            checkpoint_dir=checkpoint_dir,
            step=step,
            tokens_seen=tokens_seen,
            raw_model=raw_model,
            optimizer=optimizer,
            scaler=scaler,
            config=config,
            keep_last=keep_last,
            best_val_loss=best_val_loss,
            staging_dir=staging_dir,
            save_step_copy=True,
        )
        print(f"[ckpt] Saved final checkpoint {saved_ckpt_path}")

    return {
        "start_step": start_step,
        "final_step": step,
        "tokens_seen": tokens_seen,
        "last_loss": last_loss,
        "val_loss": last_val_loss,
        "best_val_loss": best_val_loss,
        "checkpoint_path": str(saved_ckpt_path) if saved_ckpt_path else None,
        "num_parameters": total_params,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pretrain SmallLM from memmap binary data.")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--override",
        "-o",
        action="append",
        default=[],
        help="Override config values with section.key=value (repeatable).",
    )
    parser.add_argument("--device", type=str, default=None, help="Shortcut for train.device.")
    parser.add_argument("--dtype", type=str, default=None, help="Shortcut for train.dtype.")
    parser.add_argument("--max-steps", type=int, default=None, help="Shortcut for train.max_steps.")
    parser.add_argument("--data-dir", type=str, default=None, help="Shortcut for data.data_dir.")
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=None,
        help="Shortcut for train.checkpoint_dir.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Shortcut for seed.")
    parser.add_argument(
        "--auto-resume",
        dest="auto_resume",
        action="store_true",
        default=None,
        help="Enable auto-resume from latest checkpoint.",
    )
    parser.add_argument(
        "--no-auto-resume",
        dest="auto_resume",
        action="store_false",
        help="Disable auto-resume and start from step 0.",
    )
    parser.add_argument(
        "--compile",
        dest="compile",
        action="store_true",
        default=None,
        help="Enable torch.compile.",
    )
    parser.add_argument(
        "--no-compile",
        dest="compile",
        action="store_false",
        help="Disable torch.compile.",
    )
    parser.add_argument(
        "--auto-gpu",
        dest="auto_gpu",
        action="store_true",
        default=None,
        help="Enable automatic GPU detection and batch/precision tuning.",
    )
    parser.add_argument(
        "--no-auto-gpu",
        dest="auto_gpu",
        action="store_false",
        help="Disable automatic GPU tuning.",
    )
    parser.add_argument(
        "--abort-on-t4",
        dest="abort_on_t4",
        action="store_true",
        default=None,
        help="Abort cleanly if a T4 GPU is detected under --auto-gpu.",
    )
    parser.add_argument(
        "--no-abort-on-t4",
        dest="abort_on_t4",
        action="store_false",
        help="Allow running on T4 GPU (falls back to fp16).",
    )
    parser.add_argument(
        "--save-interval-minutes",
        type=float,
        default=None,
        help="Save checkpoint every N minutes (default: 5.0; <=0 disables).",
    )
    parser.add_argument(
        "--local-ckpt-staging-dir",
        type=str,
        default=None,
        help="Local staging directory before atomic copy to checkpoint_dir.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = load_yaml_config(args.config)

    overrides = list(args.override)
    if args.device is not None:
        overrides.append(f"train.device={args.device}")
    if args.dtype is not None:
        overrides.append(f"train.dtype={args.dtype}")
    if args.max_steps is not None:
        overrides.append(f"train.max_steps={args.max_steps}")
    if args.data_dir is not None:
        overrides.append(f"data.data_dir={args.data_dir}")
    if args.checkpoint_dir is not None:
        overrides.append(f"train.checkpoint_dir={args.checkpoint_dir}")
    if args.seed is not None:
        overrides.append(f"seed={args.seed}")
    if args.auto_resume is not None:
        overrides.append(f"train.auto_resume={'true' if args.auto_resume else 'false'}")
    if args.compile is not None:
        overrides.append(f"train.compile={'true' if args.compile else 'false'}")

    if overrides:
        config = apply_overrides(config, overrides)

    train_section = config.setdefault("train", {})
    if args.auto_gpu is not None:
        train_section["auto_gpu"] = args.auto_gpu
    if args.abort_on_t4 is not None:
        train_section["abort_on_t4"] = args.abort_on_t4
    if args.save_interval_minutes is not None:
        train_section["save_interval_minutes"] = args.save_interval_minutes
    if args.local_ckpt_staging_dir is not None:
        train_section["local_ckpt_staging_dir"] = args.local_ckpt_staging_dir

    try:
        train(config)
    except T4AbortError as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(2)
    except _SigtermInterrupt:
        sys.exit(143)
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
