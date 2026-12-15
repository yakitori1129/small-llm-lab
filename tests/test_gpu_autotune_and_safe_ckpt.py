from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config import load_yaml_config
from src.gpu_autotune import (
    GpuSpec,
    T4AbortError,
    autotune_for_gpu,
    format_autotune_summary,
)
from src.model import ModelConfig, SmallLM
from src.prepare_data import prepare_tokens_from_iterator
from src.train import (
    _make_grad_scaler,
    configure_optimizer,
    save_checkpoint,
    train,
)


class _DummyAsciiTokenizer:
    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = vocab_size
        self.eos_token_id = 0
        self.name_or_path = "dummy-ascii"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [max(1, min(self.vocab_size - 1, ord(c))) for c in text]

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(
            chr(i) if 32 <= i < 127 else " "
            for i in token_ids
            if not (skip_special_tokens and i == self.eos_token_id)
        )


def _make_dummy_dataset(data_dir: Path, tok: _DummyAsciiTokenizer) -> None:
    texts = [
        "Once upon a time there was a little fox who explored the forest. ",
        "Every day the fox learned new trails under the bright morning sky. ",
    ] * 40
    prepare_tokens_from_iterator(
        texts,
        tokenizer=tok,
        output_dir=data_dir,
        val_ratio=0.15,
        max_tokens=1600,
        seed=42,
        chunk_size=128,
    )


def _base_train_cfg(data_dir: Path, ckpt_dir: Path, staging_dir: Path) -> dict[str, Any]:
    return {
        "seed": 42,
        "data": {
            "data_dir": str(data_dir),
            "tokenizer_name": "dummy-ascii",
        },
        "model": {
            "vocab_size": None,
            "d_model": 32,
            "n_layers": 2,
            "n_heads": 4,
            "n_kv_heads": 2,
            "mlp_hidden_dim": 64,
            "max_seq_len": 16,
            "rope_theta": 10000.0,
            "norm_eps": 1e-6,
            "dropout": 0.0,
            "tie_word_embeddings": True,
        },
        "train": {
            "device": "cpu",
            "dtype": "fp32",
            "auto_gpu": False,
            "abort_on_t4": True,
            "compile": False,
            "grad_checkpointing": False,
            "micro_batch_size": 2,
            "grad_accum_steps": 1,
            "max_steps": 3,
            "learning_rate": 1e-3,
            "min_lr": 1e-4,
            "warmup_steps": 1,
            "weight_decay": 0.01,
            "beta1": 0.9,
            "beta2": 0.95,
            "grad_clip": 1.0,
            "num_workers": 0,
            "log_interval": 1,
            "eval_interval": 1,
            "eval_steps": 2,
            "sample_interval": 0,
            "save_interval": 1,
            "save_interval_minutes": 5.0,
            "local_ckpt_staging_dir": str(staging_dir),
            "keep_last_checkpoints": 3,
            "checkpoint_dir": str(ckpt_dir),
            "auto_resume": True,
        },
        "sampling": {"prompts": []},
    }


def test_gpu_autotune_preserves_effective_batch_across_gpus() -> None:
    specs = [
        ("L4", GpuSpec("NVIDIA L4", 24 * (1024**3), (8, 9)), "bf16", True, True, True, True, "24gb"),
        ("A100_40", GpuSpec("NVIDIA A100-SXM4-40GB", 40 * (1024**3), (8, 0)), "bf16", True, True, True, False, "40gb"),
        ("A100_80", GpuSpec("NVIDIA A100-SXM4-80GB", 80 * (1024**3), (8, 0)), "bf16", True, True, True, False, "80gb+"),
        ("H100", GpuSpec("NVIDIA H100 80GB HBM3", 80 * (1024**3), (9, 0)), "bf16", True, True, True, False, "80gb+"),
        ("RTX_PRO_6000", GpuSpec("NVIDIA RTX PRO 6000", 96 * (1024**3), (12, 0)), "bf16", True, True, True, False, "80gb+"),
        ("V100", GpuSpec("Tesla V100-SXM2-16GB", 16 * (1024**3), (7, 0)), "fp16", False, False, False, True, "16gb"),
    ]

    for effective_batch in (128, 48):
        for _, spec, exp_dtype, exp_tf32, exp_fused, exp_compile, exp_ckpt, exp_tier in specs:
            res = autotune_for_gpu(
                spec,
                effective_batch_sequences=effective_batch,
                max_seq_len=1024,
                abort_on_t4=True,
            )
            assert res.micro_batch_size * res.grad_accum_steps == effective_batch
            assert res.effective_batch_sequences == effective_batch
            assert res.dtype == exp_dtype
            assert res.tf32 is exp_tf32
            assert res.fused_adamw is exp_fused
            assert res.compile is exp_compile
            assert res.grad_checkpointing is exp_ckpt
            assert res.tier == exp_tier

            banner = format_autotune_summary(res, max_seq_len=1024)
            assert spec.name in banner
            assert f"dtype={exp_dtype}" in banner
            assert f"{effective_batch} seqs/step" in banner


def test_gpu_autotune_t4_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    t4_spec = GpuSpec("Tesla T4", 15 * (1024**3), (7, 5))
    with pytest.raises(T4AbortError, match="T4"):
        autotune_for_gpu(t4_spec, effective_batch_sequences=128, abort_on_t4=True)

    fallback = autotune_for_gpu(t4_spec, effective_batch_sequences=128, abort_on_t4=False)
    assert fallback.dtype == "fp16"
    assert fallback.compile is False
    assert fallback.tf32 is False
    assert fallback.fused_adamw is False
    assert fallback.micro_batch_size * fallback.grad_accum_steps == 128

    # End-to-end guard inside train() without CUDA hardware via mocked detect_gpu_spec.
    tok = _DummyAsciiTokenizer()
    data_dir = tmp_path / "data"
    ckpt_dir = tmp_path / "ckpts"
    staging_dir = tmp_path / "staging"
    _make_dummy_dataset(data_dir, tok)

    cfg = _base_train_cfg(data_dir, ckpt_dir, staging_dir)
    cfg["train"]["device"] = "cuda"
    cfg["train"]["auto_gpu"] = True
    cfg["train"]["abort_on_t4"] = True

    monkeypatch.setattr("src.train.detect_gpu_spec", lambda dev=0: t4_spec)
    with pytest.raises(T4AbortError, match="Tesla T4"):
        train(cfg, tokenizer=tok)
    assert not ckpt_dir.exists()


def test_safe_two_generation_checkpoint_via_local_staging(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "drive_ckpts"
    staging_dir = tmp_path / "local_staging"

    model = SmallLM(
        ModelConfig(
            vocab_size=128,
            d_model=32,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            mlp_hidden_dim=64,
            max_seq_len=16,
        )
    )
    opt = configure_optimizer(model, 1e-3, 0.01, 0.9, 0.95, device_type="cpu")
    scaler = _make_grad_scaler(torch.device("cpu"), torch.float32)

    save_checkpoint(
        ckpt_dir,
        step=1,
        tokens_seen=32,
        raw_model=model,
        optimizer=opt,
        scaler=scaler,
        config={"seed": 42},
        best_val_loss=3.25,
        staging_dir=staging_dir,
        save_step_copy=False,
    )
    assert (ckpt_dir / "latest.pt").is_file()
    assert not (ckpt_dir / "prev.pt").exists()
    assert not (ckpt_dir / "latest.pt.tmp").exists()
    assert list(staging_dir.iterdir()) == []

    save_checkpoint(
        ckpt_dir,
        step=2,
        tokens_seen=64,
        raw_model=model,
        optimizer=opt,
        scaler=scaler,
        config={"seed": 42},
        best_val_loss=2.75,
        staging_dir=staging_dir,
        save_step_copy=False,
    )
    assert (ckpt_dir / "latest.pt").is_file()
    assert (ckpt_dir / "prev.pt").is_file()
    assert not (ckpt_dir / "latest.pt.tmp").exists()
    assert list(staging_dir.iterdir()) == []

    latest_payload = torch.load(ckpt_dir / "latest.pt", map_location="cpu", weights_only=False)
    prev_payload = torch.load(ckpt_dir / "prev.pt", map_location="cpu", weights_only=False)
    assert latest_payload["step"] == 2
    assert latest_payload["best_val_loss"] == pytest.approx(2.75)
    assert prev_payload["step"] == 1
    assert prev_payload["best_val_loss"] == pytest.approx(3.25)


def test_time_based_five_minute_checkpoint_save(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tok = _DummyAsciiTokenizer()
    data_dir = tmp_path / "data"
    ckpt_dir = tmp_path / "ckpts"
    staging_dir = tmp_path / "staging"
    _make_dummy_dataset(data_dir, tok)

    cfg = _base_train_cfg(data_dir, ckpt_dir, staging_dir)
    cfg["train"]["max_steps"] = 3
    cfg["train"]["save_interval"] = 1000  # disabled for 3 steps; only timer + final should save
    cfg["train"]["save_interval_minutes"] = 5.0

    # time.monotonic() calls:
    # 1) initial last_save_time = 0.0
    # 2) step 1 check = 10.0 (< 300s -> no save)
    # 3) step 2 check = 305.0 (>= 300s -> triggers 5m timer save!)
    # 4) reset last_save_time after step 2 save = 305.0
    # 5) step 3 check = 315.0 (< 300s -> no timer save, final save happens after loop)
    clock_ticks = iter([0.0, 10.0, 305.0, 305.0, 315.0, 320.0])
    monkeypatch.setattr("src.train.time.monotonic", lambda: next(clock_ticks, 320.0))

    res = train(cfg, tokenizer=tok)
    assert res["final_step"] == 3
    assert (ckpt_dir / "latest.pt").is_file()
    assert (ckpt_dir / "prev.pt").is_file()

    prev_payload = torch.load(ckpt_dir / "prev.pt", map_location="cpu", weights_only=False)
    latest_payload = torch.load(ckpt_dir / "latest.pt", map_location="cpu", weights_only=False)
    assert prev_payload["step"] == 2  # saved by 5-minute timer
    assert latest_payload["step"] == 3  # saved at end of training


def test_resume_falls_back_to_prev_when_latest_corrupted(tmp_path: Path) -> None:
    tok = _DummyAsciiTokenizer()
    data_dir = tmp_path / "data"
    ckpt_dir = tmp_path / "ckpts"
    staging_dir = tmp_path / "staging"
    _make_dummy_dataset(data_dir, tok)

    cfg = _base_train_cfg(data_dir, ckpt_dir, staging_dir)
    cfg["train"]["max_steps"] = 2
    cfg["train"]["save_interval"] = 1
    cfg["train"]["save_interval_minutes"] = 0.0
    res1 = train(cfg, tokenizer=tok)
    assert res1["final_step"] == 2
    assert (ckpt_dir / "prev.pt").is_file()
    assert (ckpt_dir / "latest.pt").is_file()

    # Simulate cross-GPU checkpoint saved with fused=True inside prev.pt,
    # and corrupt latest.pt as can happen on Google Drive FUSE interrupts.
    prev_payload = torch.load(ckpt_dir / "prev.pt", map_location="cpu", weights_only=False)
    assert prev_payload["step"] == 1
    for grp in prev_payload["optimizer_state_dict"]["param_groups"]:
        grp["fused"] = True
    torch.save(prev_payload, ckpt_dir / "prev.pt")

    (ckpt_dir / "step_0000002.pt").unlink()
    (ckpt_dir / "latest.pt").write_bytes(b"CORRUPTED_TRUNCATED_FILE")

    cfg_resume = _base_train_cfg(data_dir, ckpt_dir, staging_dir)
    cfg_resume["train"]["max_steps"] = 3
    cfg_resume["train"]["save_interval"] = 1
    cfg_resume["train"]["save_interval_minutes"] = 0.0
    res2 = train(cfg_resume, tokenizer=tok)
    assert res2["start_step"] == 1
    assert res2["final_step"] == 3
    assert math.isfinite(res2["last_loss"])
    assert math.isfinite(res2["best_val_loss"])

    latest_after = torch.load(ckpt_dir / "latest.pt", map_location="cpu", weights_only=False)
    assert latest_after["step"] == 3


def test_keyboard_interrupt_emergency_save(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tok = _DummyAsciiTokenizer()
    data_dir = tmp_path / "data"
    ckpt_dir = tmp_path / "ckpts"
    staging_dir = tmp_path / "staging"
    _make_dummy_dataset(data_dir, tok)

    cfg = _base_train_cfg(data_dir, ckpt_dir, staging_dir)
    cfg["train"]["max_steps"] = 3
    cfg["train"]["save_interval"] = 1000  # only emergency save should fire at step 1
    cfg["train"]["save_interval_minutes"] = 0.0

    orig_forward = SmallLM.forward
    call_count = {"n": 0}

    def _interrupt_on_second_step(self: SmallLM, input_ids: torch.Tensor, targets: torch.Tensor | None = None):
        call_count["n"] += 1
        if targets is not None and call_count["n"] == 2:
            raise KeyboardInterrupt("Simulated Colab preemption")
        return orig_forward(self, input_ids, targets)

    monkeypatch.setattr(SmallLM, "forward", _interrupt_on_second_step)
    with pytest.raises(KeyboardInterrupt):
        train(cfg, tokenizer=tok)

    assert (ckpt_dir / "latest.pt").is_file()
    emergency = torch.load(ckpt_dir / "latest.pt", map_location="cpu", weights_only=False)
    assert emergency["step"] == 1

    # Restore forward and resume cleanly to step 3.
    monkeypatch.setattr(SmallLM, "forward", orig_forward)
    res_resume = train(cfg, tokenizer=tok)
    assert res_resume["start_step"] == 1
    assert res_resume["final_step"] == 3


def test_colab_ja_config_and_notebooks_upgrades() -> None:
    pretrain_cfg = load_yaml_config(_REPO_ROOT / "configs/colab_ja_100m_pretrain.yaml")
    assert pretrain_cfg["train"]["auto_gpu"] is True
    assert pretrain_cfg["train"]["abort_on_t4"] is True
    assert pretrain_cfg["train"]["save_interval_minutes"] == pytest.approx(5.0)
    assert pretrain_cfg["train"]["local_ckpt_staging_dir"] == "/tmp/small_llm_ckpt"

    cpu_nb = json.loads(
        (_REPO_ROOT / "notebooks/01_prepare_ja_data_cpu.ipynb").read_text(encoding="utf-8")
    )
    gpu_nb = json.loads(
        (_REPO_ROOT / "notebooks/02_train_ja_100m_gpu.ipynb").read_text(encoding="utf-8")
    )
    assert cpu_nb["nbformat"] == 4 and gpu_nb["nbformat"] == 4

    cpu_src = "\n".join("".join(c["source"]) for c in cpu_nb["cells"])
    gpu_src = "\n".join("".join(c["source"]) for c in gpu_nb["cells"])

    assert "/content/tmp_ja_100m" in cpu_src
    assert "1000M" in cpu_src and "split" in cpu_src
    assert "drive.flush_and_unmount()" in cpu_src
    assert "force_remount=True" in cpu_src
    assert "runtime.unassign()" in cpu_src

    assert "train.bin.part.*" in gpu_src
    assert "cat" in gpu_src
    assert "expected_train_bytes" in gpu_src
    assert "--auto-gpu" in gpu_src
    assert "latest.pt" in gpu_src
    assert "drive.flush_and_unmount()" in gpu_src
    assert "runtime.unassign()" in gpu_src
