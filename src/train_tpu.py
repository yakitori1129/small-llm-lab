from __future__ import annotations

import argparse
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
from src.hf_sync import (
    download_latest_checkpoint_from_hf,
    is_hf_sync_enabled,
    upload_checkpoint_to_hf,
)
from src.model import ModelConfig, SmallLM
from src.train import (
    _copy_file_verified_fsync,
    _fsync_directory,
    append_metrics_jsonl,
    configure_optimizer,
    format_duration,
    get_lr,
    load_model_weights_only,
    resolve_max_steps,
    set_seed,
    strip_orig_mod_prefix,
)

# Optional torch_xla imports so module & checkpoint helpers work on CPU/GPU environments.
try:
    import torch_xla  # type: ignore[import-not-found]
    import torch_xla.core.xla_model as xm  # type: ignore[import-not-found]
    import torch_xla.distributed.parallel_loader as pl  # type: ignore[import-not-found]
    import torch_xla.distributed.xla_multiprocessing as xmp  # type: ignore[import-not-found]

    _HAS_XLA = True
except ImportError:
    torch_xla = None  # type: ignore[assignment]
    xm = None  # type: ignore[assignment]
    pl = None  # type: ignore[assignment]
    xmp = None  # type: ignore[assignment]
    _HAS_XLA = False

_STEP_CKPT_RE = re.compile(r"^step_(\d+)\.pt$")


class _SigtermInterrupt(BaseException):
    """Raised on SIGTERM so the TPU training loop saves an emergency checkpoint."""


def is_xla_available() -> bool:
    """Return True when torch_xla is importable in the current environment."""
    return _HAS_XLA


def detect_xla_topology() -> dict[str, Any]:
    """Detect XLA TPU availability and logical chip count without crashing on non-TPU hosts."""
    if not _HAS_XLA:
        return {"available": False, "num_chips": 0, "device_kind": "none"}

    num_chips = 1
    try:
        import torch_xla.runtime as xr  # type: ignore[import-not-found]

        num_chips = max(1, int(xr.global_runtime_device_count()))
    except Exception:
        try:
            devices = xm.get_xla_supported_devices()
            num_chips = max(1, len(devices))
        except Exception:
            num_chips = 1

    device_kind = "tpu"
    try:
        hw = str(xm.xla_device_hw(xm.xla_device()))
        if hw:
            device_kind = hw
    except Exception:
        pass

    return {
        "available": True,
        "num_chips": num_chips,
        "device_kind": device_kind,
    }


def compute_tpu_batch_plan(
    global_effective_batch_sequences: int,
    world_size: int,
    preferred_micro_batch: int = 8,
) -> tuple[int, int]:
    """Choose static (micro_batch_size, grad_accum_steps) preserving global effective batch size."""
    if global_effective_batch_sequences < 1:
        raise ValueError(
            f"global_effective_batch_sequences must be >= 1, got {global_effective_batch_sequences}"
        )
    if world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size}")

    per_chip_total = max(1, global_effective_batch_sequences // world_size)
    if global_effective_batch_sequences % world_size != 0:
        raise ValueError(
            f"Global effective batch ({global_effective_batch_sequences}) must be divisible "
            f"by TPU world_size ({world_size})."
        )

    micro = min(max(1, int(preferred_micro_batch)), per_chip_total)
    while micro > 1 and per_chip_total % micro != 0:
        micro -= 1
    grad_accum = per_chip_total // micro
    return micro, grad_accum


def move_state_dict_to_cpu(obj: Any) -> Any:
    """Recursively detach and copy all torch.Tensor leaves to CPU memory."""
    if torch.is_tensor(obj):
        return obj.detach().to(device="cpu").clone()
    if isinstance(obj, dict):
        return {k: move_state_dict_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [move_state_dict_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(move_state_dict_to_cpu(v) for v in obj)
    return obj


def build_tpu_checkpoint_payload(
    *,
    step: int,
    tokens_seen: int,
    raw_model: SmallLM,
    optimizer: torch.optim.Optimizer,
    config: dict[str, Any],
    best_val_loss: float = float("inf"),
) -> dict[str, Any]:
    """Build a CPU-tensorized checkpoint dict with schema identical to src/train.py."""
    cpu_model_state = move_state_dict_to_cpu(strip_orig_mod_prefix(raw_model.state_dict()))
    cpu_optim_state = move_state_dict_to_cpu(optimizer.state_dict())

    return {
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "best_val_loss": float(best_val_loss),
        "model_config": raw_model.config.to_dict(),
        "model_state_dict": cpu_model_state,
        "optimizer_state_dict": cpu_optim_state,
        "scaler_state_dict": None,
        "config": config,
        "rng_state": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state().cpu(),
            "torch_cuda": None,
        },
    }


def save_tpu_checkpoint(
    checkpoint_dir: str | Path,
    step: int,
    tokens_seen: int,
    raw_model: SmallLM,
    optimizer: torch.optim.Optimizer,
    config: dict[str, Any],
    keep_last: int = 1,
    best_val_loss: float = float("inf"),
    staging_dir: str | Path | None = "/tmp/small_llm_ckpt",
    save_step_copy: bool = True,
) -> Path:
    """Save CPU-tensorized latest.pt compatible with src/train.py via staged atomic write."""
    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    stage_root = Path(staging_dir) if staging_dir else ckpt_dir
    stage_root.mkdir(parents=True, exist_ok=True)

    payload = build_tpu_checkpoint_payload(
        step=step,
        tokens_seen=tokens_seen,
        raw_model=raw_model,
        optimizer=optimizer,
        config=config,
        best_val_loss=best_val_loss,
    )

    staged_path = stage_root / f".tpu_ckpt_stage_{step:07d}_{uuid.uuid4().hex}.pt.tmp"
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


def load_tpu_checkpoint_with_fallback(
    checkpoint_dir: str | Path,
    raw_model: SmallLM,
    optimizer: torch.optim.Optimizer,
    *,
    is_master: bool = True,
) -> dict[str, Any] | None:
    """Restore model & optimizer from CPU/CUDA/TPU latest.pt (falling back to prev.pt/step_*.pt)."""
    candidates = list_checkpoint_candidates(checkpoint_dir)
    if not candidates:
        return None

    errors: list[tuple[Path, Exception]] = []
    for candidate in candidates:
        try:
            ckpt = torch.load(candidate, map_location="cpu", weights_only=False)
            if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
                raise ValueError(f"Invalid checkpoint structure at {candidate}")

            state_dict = strip_orig_mod_prefix(ckpt["model_state_dict"])
            raw_model.load_state_dict(state_dict, strict=True)

            opt_state = ckpt.get("optimizer_state_dict")
            if opt_state is not None:
                # Strip CUDA-only fused flag so AdamW loads seamlessly on XLA/CPU.
                target_fused = [
                    ("fused" in g, g.get("fused")) for g in optimizer.param_groups
                ]
                optimizer.load_state_dict(opt_state)
                for group, (had_fused, val_fused) in zip(
                    optimizer.param_groups, target_fused
                ):
                    if had_fused:
                        group["fused"] = val_fused
                    else:
                        group.pop("fused", None)

            rng_state = ckpt.get("rng_state")
            if isinstance(rng_state, dict):
                if rng_state.get("python") is not None:
                    random.setstate(rng_state["python"])
                if rng_state.get("numpy") is not None:
                    np.random.set_state(rng_state["numpy"])
                if rng_state.get("torch_cpu") is not None:
                    cpu_rng = rng_state["torch_cpu"]
                    if hasattr(cpu_rng, "cpu"):
                        cpu_rng = cpu_rng.cpu()
                    torch.set_rng_state(cpu_rng)

            return {
                "step": int(ckpt.get("step", 0)),
                "tokens_seen": int(ckpt.get("tokens_seen", 0)),
                "best_val_loss": float(ckpt.get("best_val_loss", float("inf"))),
                "path": candidate,
            }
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
            if is_master:
                print(
                    f"[tpu_ckpt] Warning: failed to load {candidate} "
                    f"({type(exc).__name__}: {exc}); trying fallback...",
                    flush=True,
                )

    details = "; ".join(f"{p.name}: {e}" for p, e in errors)
    raise RuntimeError(
        f"All checkpoint candidates in {checkpoint_dir} failed to load: {details}"
    )


def _evaluate_tpu(
    model: SmallLM,
    val_loader: Any,
    device: torch.device,
    *,
    use_bf16: bool,
    eval_steps: int,
    use_xla: bool,
) -> float:
    was_training = model.training
    model.eval()
    losses: list[torch.Tensor] = []
    try:
        with torch.no_grad():
            for batch_idx, (x, y) in enumerate(val_loader):
                if batch_idx >= eval_steps:
                    break
                if not use_xla:
                    x = x.to(device)
                    y = y.to(device)
                if use_bf16:
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=True):
                        _, loss = model(x, y)
                else:
                    _, loss = model(x, y)
                if loss is not None:
                    losses.append(loss.detach().float())
                if use_xla and xm is not None:
                    xm.mark_step()
    finally:
        if was_training:
            model.train()

    if not losses:
        return float("nan")
    mean_loss = torch.stack(losses).mean()
    if use_xla and xm is not None:
        mean_loss = xm.mesh_reduce("val_loss_reduce", mean_loss.item(), lambda vals: sum(vals) / len(vals))
        return float(mean_loss)
    return float(mean_loss.item())


def run_tpu_training(
    config: dict[str, Any],
    *,
    rank: int = 0,
    world_size: int = 1,
    device: torch.device | None = None,
    use_xla: bool = False,
) -> dict[str, Any]:
    """Run static-shape bf16 pretraining on XLA TPU (or CPU simulation for tests)."""
    seed = int(config.get("seed", 42))
    set_seed(seed + rank)

    data_cfg = dict(config.get("data", {}))
    model_cfg_dict = dict(config.get("model", {}))
    train_cfg = dict(config.get("train", {}))

    if device is None:
        device = xm.xla_device() if (use_xla and xm is not None) else torch.device("cpu")
    is_master = rank == 0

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
    use_bf16 = str(train_cfg.get("dtype", "bf16")).lower() in ("bf16", "bfloat16")
    grad_checkpointing = bool(train_cfg.get("grad_checkpointing", False))

    global_effective_batch = int(train_cfg.get("micro_batch_size", 8)) * int(
        train_cfg.get("grad_accum_steps", 16)
    )
    preferred_micro = int(train_cfg.get("tpu_micro_batch_size", train_cfg.get("micro_batch_size", 8)))
    micro_batch_size, grad_accum_steps = compute_tpu_batch_plan(
        global_effective_batch_sequences=global_effective_batch,
        world_size=world_size,
        preferred_micro_batch=preferred_micro,
    )

    tokens_per_step = micro_batch_size * grad_accum_steps * world_size * model_cfg.max_seq_len
    max_steps = resolve_max_steps(train_cfg, tokens_per_step)
    learning_rate = float(train_cfg.get("learning_rate", 3e-4))
    min_lr = float(train_cfg.get("min_lr", 3e-5))
    warmup_steps = int(train_cfg.get("warmup_steps", 400))
    weight_decay = float(train_cfg.get("weight_decay", 0.1))
    beta1 = float(train_cfg.get("beta1", 0.9))
    beta2 = float(train_cfg.get("beta2", 0.95))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    num_workers = int(train_cfg.get("num_workers", 0))
    log_interval = int(train_cfg.get("log_interval", 10))
    eval_interval = int(train_cfg.get("eval_interval", 250))
    eval_steps = int(train_cfg.get("eval_steps", 20))
    save_interval = int(train_cfg.get("save_interval", 500))
    save_interval_minutes = float(train_cfg.get("save_interval_minutes", 15.0))
    save_interval_seconds = save_interval_minutes * 60.0 if save_interval_minutes > 0 else 0.0
    staging_dir = train_cfg.get("local_ckpt_staging_dir", "/tmp/small_llm_ckpt")
    keep_last = int(train_cfg.get("keep_last_checkpoints", 1))
    max_wall_minutes = float(train_cfg.get("max_wall_minutes") or 0.0)
    max_wall_seconds = max_wall_minutes * 60.0 if max_wall_minutes > 0 else 0.0
    checkpoint_dir = Path(train_cfg.get("checkpoint_dir", "checkpoints/tpu"))
    auto_resume = bool(train_cfg.get("auto_resume", True))
    init_from = train_cfg.get("init_from")
    hf_repo_id = train_cfg.get("hf_repo_id")
    hf_upload_interval_minutes = float(train_cfg.get("hf_upload_interval_minutes", 180.0))
    hf_upload_interval_seconds = (
        hf_upload_interval_minutes * 60.0 if hf_upload_interval_minutes > 0 else 0.0
    )
    hf_sync_enabled = is_hf_sync_enabled(hf_repo_id)

    raw_model = SmallLM(model_cfg)
    raw_model.set_gradient_checkpointing(grad_checkpointing)
    raw_model.to(device)

    optimizer = configure_optimizer(
        raw_model,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        beta1=beta1,
        beta2=beta2,
        device_type="cpu",
        use_fused=False,
    )

    train_loader = build_dataloader(
        bin_path=data_dir / "train.bin",
        dtype=meta["dtype"],
        seq_len=model_cfg.max_seq_len,
        batch_size=micro_batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=True,
        distributed=(world_size > 1),
        rank=rank,
        world_size=world_size,
        seed=seed,
    )
    val_bin = data_dir / "val.bin"
    val_loader = (
        build_dataloader(
            bin_path=val_bin,
            dtype=meta["dtype"],
            seq_len=model_cfg.max_seq_len,
            batch_size=micro_batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=False,
            drop_last=True,
            distributed=(world_size > 1),
            rank=rank,
            world_size=world_size,
            seed=seed,
        )
        if val_bin.is_file()
        else None
    )

    if use_xla and pl is not None:
        train_stream_loader: Any = pl.MpDeviceLoader(train_loader, device)
        val_stream_loader: Any = (
            pl.MpDeviceLoader(val_loader, device) if val_loader is not None else None
        )
    else:
        train_stream_loader = train_loader
        val_stream_loader = val_loader

    start_step = 0
    tokens_seen = 0
    best_val_loss = float("inf")

    if auto_resume and is_master and hf_sync_enabled and not list_checkpoint_candidates(checkpoint_dir):
        download_latest_checkpoint_from_hf(
            repo_id=str(hf_repo_id),
            checkpoint_dir=checkpoint_dir,
            filename="latest.pt",
        )
    if use_xla and xm is not None and world_size > 1:
        xm.rendezvous("hf_download_done")

    if auto_resume:
        restored = load_tpu_checkpoint_with_fallback(
            checkpoint_dir=checkpoint_dir,
            raw_model=raw_model,
            optimizer=optimizer,
            is_master=is_master,
        )
        if restored is not None:
            start_step = restored["step"]
            tokens_seen = restored["tokens_seen"]
            best_val_loss = restored["best_val_loss"]
            if is_master:
                print(
                    f"[train_tpu] Resumed from {restored['path']} "
                    f"(step={start_step}, tokens_seen={tokens_seen:,}, best_val_loss={best_val_loss:.4f})",
                    flush=True,
                )

    if start_step == 0 and init_from:
        resolved_init = load_model_weights_only(init_from, raw_model, device)
        if is_master:
            print(
                f"[train_tpu] Initialized weights from {resolved_init} "
                "(step=0, tokens_seen=0, fresh AdamW)",
                flush=True,
            )

    total_params = raw_model.num_parameters(non_embedding=False)
    active_params = raw_model.num_active_parameters(non_embedding=False, include_mtp=False)
    if is_master:
        print(
            f"[train_tpu] device={device} | xla={use_xla} | world_size={world_size} | "
            f"bf16={use_bf16} | grad_ckpt={grad_checkpointing} | "
            f"micro_batch={micro_batch_size} | grad_accum={grad_accum_steps} | "
            f"seq_len={model_cfg.max_seq_len} | tokens/step={tokens_per_step:,}",
            flush=True,
        )
        print(
            f"[train_tpu] params={total_params:,} ({total_params / 1e6:.2f}M) | "
            f"active_inf={active_params:,} ({active_params / 1e6:.2f}M) | "
            f"vocab={model_cfg.vocab_size} | mhc={model_cfg.use_mhc} | "
            f"qk_norm={model_cfg.use_qk_norm} | gated_attn={model_cfg.use_gated_attention} | "
            f"mtp={model_cfg.num_mtp_heads}",
            flush=True,
        )
        wall_tag = f" | max_wall={max_wall_minutes:.1f}m" if max_wall_minutes > 0 else ""
        print(
            f"[train_tpu] max_steps={max_steps:,} (planned_tokens={max_steps * tokens_per_step:,}){wall_tag}",
            flush=True,
        )

    raw_model.train()
    train_epoch = 0
    sampler = getattr(train_loader, "sampler", None)
    if hasattr(sampler, "set_epoch"):
        sampler.set_epoch(train_epoch)
    train_iter = iter(train_stream_loader)

    step = start_step
    last_loss = float("nan")
    last_val_loss = float("nan")
    saved_ckpt_path: Path | None = None
    last_saved_step = start_step if start_step > 0 else -1
    last_hf_uploaded_step = start_step if start_step > 0 else -1
    exit_reason = "completed"

    run_start_perf = time.perf_counter()
    window_start = run_start_perf
    window_tokens = 0
    window_steps = 0
    init_mono = time.monotonic()
    last_save_time = init_mono
    last_hf_upload_time = init_mono

    prev_sigterm_handler = None
    installed_sigterm = False
    if threading.current_thread() is threading.main_thread() and hasattr(signal, "SIGTERM"):
        prev_sigterm_handler = signal.getsignal(signal.SIGTERM)

        def _handle_sigterm(signum: int, frame: Any) -> None:
            del signum, frame
            raise _SigtermInterrupt("SIGTERM received during TPU training")

        signal.signal(signal.SIGTERM, _handle_sigterm)
        installed_sigterm = True

    try:
        while step < max_steps:
            lr = get_lr(step, learning_rate, min_lr, warmup_steps, max_steps)
            for group in optimizer.param_groups:
                group["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            loss_accum_t = torch.zeros((), dtype=torch.float32, device=device)

            for _ in range(grad_accum_steps):
                try:
                    x, y = next(train_iter)
                except StopIteration:
                    train_epoch += 1
                    if hasattr(sampler, "set_epoch"):
                        sampler.set_epoch(train_epoch)
                    train_iter = iter(train_stream_loader)
                    x, y = next(train_iter)

                if not use_xla:
                    x = x.to(device)
                    y = y.to(device)

                if use_bf16:
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=True):
                        _, loss = raw_model(x, y)
                else:
                    _, loss = raw_model(x, y)

                assert loss is not None
                scaled_loss = loss / float(grad_accum_steps)
                scaled_loss.backward()
                loss_accum_t = loss_accum_t + scaled_loss.detach().float()

                if use_xla and xm is not None:
                    xm.mark_step()

            grad_norm_val = float("nan")
            if grad_clip > 0.0:
                gn = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), grad_clip)
                grad_norm_val = float(gn.detach().item())

            if use_xla and xm is not None:
                xm.optimizer_step(optimizer)
                xm.mark_step()
            else:
                optimizer.step()

            step += 1
            tokens_seen += tokens_per_step
            window_tokens += tokens_per_step
            window_steps += 1
            last_loss = float(loss_accum_t.item())

            now_mono = time.monotonic()
            wall_elapsed_sec = now_mono - init_mono
            if is_master:
                should_save_time = (
                    save_interval_seconds > 0.0
                    and (now_mono - last_save_time) >= save_interval_seconds
                )
                should_upload_hf_time = (
                    hf_sync_enabled
                    and hf_upload_interval_seconds > 0.0
                    and (now_mono - last_hf_upload_time) >= hf_upload_interval_seconds
                )
                should_stop_wall = (
                    max_wall_seconds > 0.0 and wall_elapsed_sec >= max_wall_seconds
                )
            else:
                should_save_time = False
                should_upload_hf_time = False
                should_stop_wall = False

            if use_xla and xm is not None and world_size > 1:
                sync_flags = torch.tensor(
                    [
                        1.0 if should_save_time else 0.0,
                        1.0 if should_upload_hf_time else 0.0,
                        1.0 if should_stop_wall else 0.0,
                    ],
                    dtype=torch.float32,
                    device=device,
                )
                sync_flags = xm.all_reduce(xm.REDUCE_MAX, sync_flags)
                xm.mark_step()
                synced = sync_flags.cpu().tolist()
                should_save_time = synced[0] > 0.5
                should_upload_hf_time = synced[1] > 0.5
                should_stop_wall = synced[2] > 0.5

            log_due = (
                step == start_step + 1
                or step % log_interval == 0
                or step == max_steps
                or should_stop_wall
            )
            if log_due and is_master:
                now_perf = time.perf_counter()
                dt = max(1e-6, now_perf - window_start)
                tok_s = window_tokens / dt
                ms_per_step = (dt / max(1, window_steps)) * 1000.0
                steps_left = max(0, max_steps - step)
                eta_sec = (steps_left * ms_per_step) / 1000.0
                elapsed_perf = now_perf - run_start_perf
                comp = getattr(raw_model, "_last_loss_components", {})
                mtp_tag = f" | mtp {comp['mtp_loss']:.4f}" if model_cfg.num_mtp_heads > 0 else ""
                print(
                    f"step {step:6d}/{max_steps} | loss {last_loss:.4f}{mtp_tag} | "
                    f"lr {lr:.2e} | grad_norm {grad_norm_val:.3f} | "
                    f"{tok_s:,.0f} tok/s | {ms_per_step:.1f} ms/step | "
                    f"elapsed {format_duration(elapsed_perf)} | eta {format_duration(eta_sec)}",
                    flush=True,
                )
                append_metrics_jsonl(
                    checkpoint_dir,
                    {
                        "event": "train",
                        "step": step,
                        "max_steps": max_steps,
                        "tokens_seen": tokens_seen,
                        "loss": last_loss,
                        "main_loss": comp.get("main_loss", last_loss),
                        "mtp_loss": comp.get("mtp_loss", 0.0),
                        "lr": lr,
                        "grad_norm": grad_norm_val,
                        "tok_per_sec": tok_s,
                        "ms_per_step": ms_per_step,
                        "elapsed_sec": elapsed_perf,
                        "eta_sec": eta_sec,
                        "backend": "xla" if use_xla else "cpu",
                    },
                )
                window_start = now_perf
                window_tokens = 0
                window_steps = 0

            eval_due = val_stream_loader is not None and (
                step % eval_interval == 0 or step == max_steps
            )
            if eval_due and val_stream_loader is not None:
                val_loss = _evaluate_tpu(
                    raw_model,
                    val_stream_loader,
                    device=device,
                    use_bf16=use_bf16,
                    eval_steps=eval_steps,
                    use_xla=use_xla,
                )
                last_val_loss = val_loss
                if math.isfinite(val_loss) and val_loss < best_val_loss:
                    best_val_loss = val_loss
                if is_master:
                    ppl = math.exp(min(20.0, val_loss)) if math.isfinite(val_loss) else float("nan")
                    elapsed_perf = time.perf_counter() - run_start_perf
                    print(
                        f"[eval] step {step:6d} | val_loss {val_loss:.4f} | ppl {ppl:.2f} | "
                        f"elapsed {format_duration(elapsed_perf)}",
                        flush=True,
                    )
                    append_metrics_jsonl(
                        checkpoint_dir,
                        {
                            "event": "eval",
                            "step": step,
                            "max_steps": max_steps,
                            "tokens_seen": tokens_seen,
                            "val_loss": val_loss,
                            "ppl": ppl,
                            "best_val_loss": best_val_loss,
                            "elapsed_sec": elapsed_perf,
                        },
                    )

            should_save_step = (save_interval > 0 and step % save_interval == 0) or step == max_steps
            if (should_save_step or should_save_time or should_upload_hf_time) and last_saved_step != step:
                if is_master:
                    saved_ckpt_path = save_tpu_checkpoint(
                        checkpoint_dir=checkpoint_dir,
                        step=step,
                        tokens_seen=tokens_seen,
                        raw_model=raw_model,
                        optimizer=optimizer,
                        config=config,
                        keep_last=keep_last,
                        best_val_loss=best_val_loss,
                        staging_dir=staging_dir,
                        save_step_copy=should_save_step,
                    )
                    last_saved_step = step
                    last_save_time = time.monotonic()
                    print(f"[tpu_ckpt] Saved {saved_ckpt_path} (latest.pt CPU-tensorized)", flush=True)
                    if hf_sync_enabled and should_upload_hf_time:
                        upload_checkpoint_to_hf(
                            repo_id=str(hf_repo_id),
                            local_path=checkpoint_dir / "latest.pt",
                            path_in_repo="latest.pt",
                            commit_message=f"TPU checkpoint step {step}",
                        )
                        last_hf_upload_time = last_save_time
                        last_hf_uploaded_step = step
                if use_xla and xm is not None and world_size > 1:
                    xm.rendezvous(f"ckpt_{step}")

            if should_stop_wall:
                exit_reason = "max_wall_minutes"
                if is_master:
                    print(
                        f"[train_tpu] Reached max_wall_minutes ({max_wall_minutes:.1f}m) at step={step}. "
                        "Saving checkpoint and exiting cleanly...",
                        flush=True,
                    )
                break
    except (KeyboardInterrupt, _SigtermInterrupt) as exc:
        sig_name = "SIGTERM" if isinstance(exc, _SigtermInterrupt) else "KeyboardInterrupt"
        if is_master and step > start_step and last_saved_step != step:
            saved_ckpt_path = save_tpu_checkpoint(
                checkpoint_dir=checkpoint_dir,
                step=step,
                tokens_seen=tokens_seen,
                raw_model=raw_model,
                optimizer=optimizer,
                config=config,
                keep_last=keep_last,
                best_val_loss=best_val_loss,
                staging_dir=staging_dir,
                save_step_copy=False,
            )
            last_saved_step = step
            print(f"[tpu_ckpt] Emergency checkpoint saved ({sig_name}): {saved_ckpt_path}", flush=True)
        if is_master and hf_sync_enabled and (checkpoint_dir / "latest.pt").is_file() and last_hf_uploaded_step != step:
            upload_checkpoint_to_hf(
                repo_id=str(hf_repo_id),
                local_path=checkpoint_dir / "latest.pt",
                path_in_repo="latest.pt",
                commit_message=f"TPU emergency checkpoint step {step} ({sig_name})",
            )
        raise
    finally:
        if installed_sigterm and prev_sigterm_handler is not None:
            signal.signal(signal.SIGTERM, prev_sigterm_handler)

    if is_master and step > start_step and last_saved_step != step:
        saved_ckpt_path = save_tpu_checkpoint(
            checkpoint_dir=checkpoint_dir,
            step=step,
            tokens_seen=tokens_seen,
            raw_model=raw_model,
            optimizer=optimizer,
            config=config,
            keep_last=keep_last,
            best_val_loss=best_val_loss,
            staging_dir=staging_dir,
            save_step_copy=(exit_reason != "max_wall_minutes"),
        )
        last_saved_step = step
        print(f"[tpu_ckpt] Saved final checkpoint {saved_ckpt_path}", flush=True)

    if is_master and hf_sync_enabled and step > start_step and (checkpoint_dir / "latest.pt").is_file() and last_hf_uploaded_step != step:
        upload_checkpoint_to_hf(
            repo_id=str(hf_repo_id),
            local_path=checkpoint_dir / "latest.pt",
            path_in_repo="latest.pt",
            commit_message=f"TPU checkpoint step {step} ({exit_reason})",
        )

    if use_xla and xm is not None and world_size > 1:
        xm.rendezvous("train_tpu_done")

    return {
        "start_step": start_step,
        "final_step": step,
        "tokens_seen": tokens_seen,
        "last_loss": last_loss,
        "val_loss": last_val_loss,
        "best_val_loss": best_val_loss,
        "checkpoint_path": str(saved_ckpt_path) if saved_ckpt_path else None,
        "num_parameters": total_params,
        "active_parameters": active_params,
        "exit_reason": exit_reason,
        "world_size": world_size,
    }


def _xla_worker_entry(index: int, config: dict[str, Any]) -> None:
    rank = int(xm.get_ordinal()) if xm is not None else int(index)
    world_size = int(xm.xrt_world_size()) if xm is not None else 1
    device = xm.xla_device() if xm is not None else torch.device("cpu")
    run_tpu_training(
        config,
        rank=rank,
        world_size=world_size,
        device=device,
        use_xla=True,
    )


def train_tpu(config: dict[str, Any], *, tpu_chips: int | None = None, device: str = "xla") -> dict[str, Any] | None:
    """Launch training on Kaggle TPU v5e-8 / Colab TPU (or CPU fallback when device='cpu')."""
    if device == "cpu":
        return run_tpu_training(
            config,
            rank=0,
            world_size=1,
            device=torch.device("cpu"),
            use_xla=False,
        )

    if not _HAS_XLA:
        raise RuntimeError(
            "torch_xla is not installed. Run on a TPU runtime (Kaggle TPU v5e-8 / Colab TPU) "
            "or pass --device cpu for local smoke testing."
        )

    topo = detect_xla_topology()
    nprocs = int(tpu_chips) if (tpu_chips is not None and tpu_chips > 0) else int(topo["num_chips"])
    print(
        f"[train_tpu] Launching XLA training: kind={topo['device_kind']} | nprocs={nprocs}",
        flush=True,
    )
    if nprocs <= 1:
        _xla_worker_entry(0, config)
    elif hasattr(torch_xla, "launch"):
        torch_xla.launch(_xla_worker_entry, args=(config,))
    else:
        xmp.spawn(_xla_worker_entry, args=(config,), nprocs=nprocs)
    return None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TPU (torch_xla) trainer for SmallLM Gen-2 with CPU-compatible latest.pt checkpoints."
    )
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument(
        "--override",
        "-o",
        action="append",
        default=[],
        help="Override config values with section.key=value (repeatable).",
    )
    parser.add_argument("--device", type=str, default="xla", help="Target device: xla (default) or cpu.")
    parser.add_argument("--dtype", type=str, default=None, help="Shortcut for train.dtype (default: bf16).")
    parser.add_argument("--max-steps", type=int, default=None, help="Shortcut for train.max_steps.")
    parser.add_argument("--data-dir", type=str, default=None, help="Shortcut for data.data_dir.")
    parser.add_argument("--checkpoint-dir", type=str, default=None, help="Shortcut for train.checkpoint_dir.")
    parser.add_argument("--seed", type=int, default=None, help="Shortcut for seed.")
    parser.add_argument("--auto-resume", dest="auto_resume", action="store_true", default=None)
    parser.add_argument("--no-auto-resume", dest="auto_resume", action="store_false")
    parser.add_argument("--init-from", type=str, default=None)
    parser.add_argument("--max-wall-minutes", type=float, default=None)
    parser.add_argument("--save-interval-minutes", type=float, default=None)
    parser.add_argument("--local-ckpt-staging-dir", type=str, default=None)
    parser.add_argument("--keep-last-checkpoints", type=int, default=None)
    parser.add_argument("--hf-repo-id", type=str, default=None)
    parser.add_argument("--hf-upload-interval-minutes", type=float, default=None)
    parser.add_argument("--micro-batch-size", type=int, default=None, help="Preferred per-chip static micro batch size.")
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--tpu-chips", type=int, default=None, help="Override detected TPU chip count.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = load_yaml_config(args.config)

    overrides = list(args.override)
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
    if overrides:
        config = apply_overrides(config, overrides)

    train_section = config.setdefault("train", {})
    if args.init_from is not None:
        train_section["init_from"] = args.init_from
    if args.max_wall_minutes is not None:
        train_section["max_wall_minutes"] = args.max_wall_minutes
    if args.save_interval_minutes is not None:
        train_section["save_interval_minutes"] = args.save_interval_minutes
    if args.local_ckpt_staging_dir is not None:
        train_section["local_ckpt_staging_dir"] = args.local_ckpt_staging_dir
    if args.keep_last_checkpoints is not None:
        train_section["keep_last_checkpoints"] = args.keep_last_checkpoints
    if args.hf_repo_id is not None:
        train_section["hf_repo_id"] = args.hf_repo_id
    if args.hf_upload_interval_minutes is not None:
        train_section["hf_upload_interval_minutes"] = args.hf_upload_interval_minutes
    if args.micro_batch_size is not None:
        train_section["tpu_micro_batch_size"] = args.micro_batch_size
    if args.num_workers is not None:
        train_section["num_workers"] = args.num_workers

    try:
        train_tpu(config, tpu_chips=args.tpu_chips, device=args.device)
    except _SigtermInterrupt:
        sys.exit(143)
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
