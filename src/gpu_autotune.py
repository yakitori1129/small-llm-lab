from __future__ import annotations

from dataclasses import dataclass

import torch


class T4AbortError(RuntimeError):
    """Raised when a T4 GPU is detected and abort_on_t4 is enabled."""


@dataclass(frozen=True)
class GpuSpec:
    name: str
    total_vram_bytes: int
    compute_capability: tuple[int, int]

    @property
    def total_vram_gb(self) -> float:
        return self.total_vram_bytes / float(1024**3)


@dataclass(frozen=True)
class AutoTuneResult:
    gpu: GpuSpec
    dtype: str
    tf32: bool
    fused_adamw: bool
    compile: bool
    micro_batch_size: int
    grad_accum_steps: int
    effective_batch_sequences: int
    grad_checkpointing: bool
    tier: str


def detect_gpu_spec(device: torch.device | int = 0) -> GpuSpec | None:
    """Inspect active CUDA device name, VRAM capacity, and compute capability."""
    if not torch.cuda.is_available():
        return None
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return None
        idx = device.index if device.index is not None else torch.cuda.current_device()
    else:
        idx = int(device)

    props = torch.cuda.get_device_properties(idx)
    return GpuSpec(
        name=str(props.name),
        total_vram_bytes=int(props.total_memory),
        compute_capability=(int(props.major), int(props.minor)),
    )


def _pick_micro_batch_and_accum(
    effective_batch_sequences: int,
    target_micro_batch: int,
) -> tuple[int, int]:
    """Choose the largest divisor m <= target_micro_batch preserving effective batch size."""
    if effective_batch_sequences <= 0:
        raise ValueError(
            f"effective_batch_sequences must be positive, got {effective_batch_sequences}"
        )
    upper = min(effective_batch_sequences, max(1, target_micro_batch))
    for m in range(upper, 0, -1):
        if effective_batch_sequences % m == 0:
            return m, effective_batch_sequences // m
    return 1, effective_batch_sequences


def autotune_for_gpu(
    spec: GpuSpec,
    effective_batch_sequences: int,
    max_seq_len: int = 1024,
    abort_on_t4: bool = True,
) -> AutoTuneResult:
    """Compute optimal precision, compile, and batch split for the detected GPU."""
    if "T4" in spec.name.upper() and abort_on_t4:
        raise T4AbortError(
            f"[auto_gpu] T4 GPU が検出されました ({spec.name}, {spec.total_vram_gb:.1f} GiB)。\n"
            "  T4 は bf16 非対応かつ 100M 事前学習には低速なため、abort_on_t4=True により安全終了します。\n"
            "  Colab では L4 / A100 / H100 / RTX PRO 6000 等の GPU を選択するか、\n"
            "  実験目的で続行したい場合は --no-abort-on-t4（または train.abort_on_t4: false）を指定してください。"
        )

    supports_ampere_plus = spec.compute_capability >= (8, 0)
    if supports_ampere_plus:
        dtype = "bf16"
        tf32 = True
        fused_adamw = True
        use_compile = True
    else:
        dtype = "fp16"
        tf32 = False
        fused_adamw = False
        use_compile = False

    vram_gb = spec.total_vram_gb
    if vram_gb >= 70.0:
        tier = "80gb+"
        base_target_mb = 64
        grad_checkpointing = False
    elif vram_gb >= 36.0:
        tier = "40gb"
        base_target_mb = 32
        grad_checkpointing = False
    elif vram_gb >= 20.0:
        tier = "24gb"
        base_target_mb = 16
        grad_checkpointing = True
    elif vram_gb >= 14.0:
        tier = "16gb"
        base_target_mb = 8
        grad_checkpointing = True
    else:
        tier = "<14gb"
        base_target_mb = 4
        grad_checkpointing = True

    scaled_target_mb = max(1, (base_target_mb * 1024) // max(1, int(max_seq_len)))
    micro_batch_size, grad_accum_steps = _pick_micro_batch_and_accum(
        effective_batch_sequences=effective_batch_sequences,
        target_micro_batch=scaled_target_mb,
    )

    return AutoTuneResult(
        gpu=spec,
        dtype=dtype,
        tf32=tf32,
        fused_adamw=fused_adamw,
        compile=use_compile,
        micro_batch_size=micro_batch_size,
        grad_accum_steps=grad_accum_steps,
        effective_batch_sequences=effective_batch_sequences,
        grad_checkpointing=grad_checkpointing,
        tier=tier,
    )


def format_autotune_summary(result: AutoTuneResult, max_seq_len: int) -> str:
    """Format a readable single-block summary of GPU auto-tuning decisions."""
    cc_major, cc_minor = result.gpu.compute_capability
    tokens_per_step = result.effective_batch_sequences * max_seq_len
    lines = [
        "================ [auto_gpu] GPU Auto-Tune Summary ================",
        f"  GPU              : {result.gpu.name} (CC {cc_major}.{cc_minor}, {result.gpu.total_vram_gb:.1f} GiB, tier={result.tier})",
        f"  Precision / Speed: dtype={result.dtype} | TF32={result.tf32} | fused_adamw={result.fused_adamw} | compile={result.compile}",
        f"  Batch / Memory   : micro_batch={result.micro_batch_size} | grad_accum={result.grad_accum_steps} | grad_ckpt={result.grad_checkpointing}",
        f"  Effective Batch  : {result.effective_batch_sequences} seqs/step ({tokens_per_step:,} tokens/step @ seq_len={max_seq_len})",
        "==================================================================",
    ]
    return "\n".join(lines)
