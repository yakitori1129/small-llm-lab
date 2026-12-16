from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoTokenizer

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.chat_format import ASSISTANT_TOKEN, EOS_TOKEN, USER_TOKEN
from src.config import load_yaml_config
from src.dataset import build_dataloader
from src.gpu_autotune import (
    GpuSpec,
    adjust_batch_for_world_size,
    autotune_for_gpu,
    format_autotune_summary,
)
from src.hf_sync import (
    download_latest_checkpoint_from_hf,
    is_hf_sync_enabled,
    upload_checkpoint_to_hf,
)
from src.model import ModelConfig, SmallLM
from src.prepare_anneal_data import (
    MixSource,
    format_dialogue_record,
    prepare_mixed_tokens,
)
from src.prepare_data import prepare_tokens_from_iterator
from src.sft import sft_train
from src.train import (
    _make_grad_scaler,
    configure_optimizer,
    load_model_weights_only,
    main as train_main,
    save_checkpoint,
    train,
)
from src.train_tokenizer import train_bpe_tokenizer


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


def _make_dummy_dataset(data_dir: Path, tok: _DummyAsciiTokenizer, max_tokens: int = 1600) -> None:
    texts = [
        "Once upon a time there was a little fox who explored the forest. ",
        "Every day the fox learned new trails under the bright morning sky. ",
    ] * 40
    prepare_tokens_from_iterator(
        texts,
        tokenizer=tok,
        output_dir=data_dir,
        val_ratio=0.15,
        max_tokens=max_tokens,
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
            "vocab_size": 128,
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
            "abort_on_t4": False,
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
            "save_interval": 1000,
            "save_interval_minutes": 0.0,
            "local_ckpt_staging_dir": str(staging_dir),
            "keep_last_checkpoints": 2,
            "checkpoint_dir": str(ckpt_dir),
            "auto_resume": True,
        },
        "sampling": {"prompts": []},
    }


def _save_tiny_checkpoint(
    ckpt_dir: Path, step: int, tokens_seen: int, fill_bias: float = 0.05
) -> tuple[Path, dict[str, torch.Tensor]]:
    model_cfg = ModelConfig(
        vocab_size=128,
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden_dim=64,
        max_seq_len=16,
    )
    model = SmallLM(model_cfg)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(fill_bias)
    opt = configure_optimizer(model, 1e-3, 0.01, 0.9, 0.95, device_type="cpu")
    scaler = _make_grad_scaler(torch.device("cpu"), torch.float32)
    path = save_checkpoint(
        checkpoint_dir=ckpt_dir,
        step=step,
        tokens_seen=tokens_seen,
        raw_model=model,
        optimizer=opt,
        scaler=scaler,
        config={"seed": 42},
        staging_dir=None,
        save_step_copy=False,
    )
    snapshot = {k: v.clone() for k, v in model.state_dict().items()}
    return path, snapshot


def test_init_from_resets_step_and_auto_resume_takes_priority(tmp_path: Path) -> None:
    tok = _DummyAsciiTokenizer()
    data_dir = tmp_path / "data"
    pretrain_dir = tmp_path / "pretrain_ckpt"
    anneal_dir = tmp_path / "anneal_ckpt"
    staging_dir = tmp_path / "staging"
    _make_dummy_dataset(data_dir, tok)

    pretrain_ckpt, expected_weights = _save_tiny_checkpoint(
        pretrain_dir, step=15, tokens_seen=9999, fill_bias=0.123
    )

    # Verify load_model_weights_only loads exact pretrained weights directly.
    fresh_model = SmallLM(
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
    load_model_weights_only(pretrain_ckpt, fresh_model, torch.device("cpu"))
    for key, tensor in expected_weights.items():
        assert torch.equal(fresh_model.state_dict()[key], tensor)

    # First annealing run with --init-from and empty anneal_dir starts at step=0, tokens_seen=0.
    cfg = _base_train_cfg(data_dir, anneal_dir, staging_dir)
    cfg["train"]["init_from"] = str(pretrain_ckpt)
    cfg["train"]["max_steps"] = 2
    cfg["train"]["auto_resume"] = True

    res1 = train(cfg, tokenizer=tok)
    tokens_per_step = 2 * 1 * 16
    assert res1["start_step"] == 0
    assert res1["final_step"] == 2
    assert res1["tokens_seen"] == 2 * tokens_per_step
    assert (anneal_dir / "latest.pt").is_file()

    saved1 = torch.load(anneal_dir / "latest.pt", map_location="cpu", weights_only=False)
    assert saved1["step"] == 2

    # Second run with BOTH init_from AND auto_resume=True must resume from anneal_dir/latest.pt.
    cfg["train"]["max_steps"] = 4
    res2 = train(cfg, tokenizer=tok)
    assert res2["start_step"] == 2
    assert res2["final_step"] == 4
    assert res2["tokens_seen"] == 4 * tokens_per_step


def test_max_wall_minutes_graceful_exit_and_save(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tok = _DummyAsciiTokenizer()
    data_dir = tmp_path / "data"
    ckpt_dir = tmp_path / "ckpts"
    staging_dir = tmp_path / "staging"
    _make_dummy_dataset(data_dir, tok)

    cfg = _base_train_cfg(data_dir, ckpt_dir, staging_dir)
    cfg["train"]["max_steps"] = 10
    cfg["train"]["save_interval"] = 1000
    cfg["train"]["save_interval_minutes"] = 0.0
    cfg["train"]["max_wall_minutes"] = 5.0  # 300s

    # Ticks: init=0.0, step1=100.0 (<300s), step2=305.0 (>=300s -> stop gracefully)
    ticks = iter([0.0, 100.0, 305.0, 305.0])
    monkeypatch.setattr("src.train.time.monotonic", lambda: next(ticks, 305.0))

    res = train(cfg, tokenizer=tok)
    assert res["final_step"] == 2
    assert res["exit_reason"] == "max_wall_minutes"
    assert (ckpt_dir / "latest.pt").is_file()
    payload = torch.load(ckpt_dir / "latest.pt", map_location="cpu", weights_only=False)
    assert payload["step"] == 2

    # Verify CLI main() returns cleanly (exit code 0) on max-wall-minutes exit.
    ckpt_dir_cli = tmp_path / "ckpts_cli"
    cli_cfg = _base_train_cfg(data_dir, ckpt_dir_cli, staging_dir)
    cli_cfg["train"]["max_steps"] = 10
    cli_cfg["train"]["save_interval"] = 1000
    cli_cfg["train"]["save_interval_minutes"] = 0.0
    cfg_path = tmp_path / "wall_test.yaml"
    cfg_path.write_text(yaml.safe_dump(cli_cfg), encoding="utf-8")

    ticks_cli = iter([0.0, 305.0, 305.0])
    monkeypatch.setattr("src.train.time.monotonic", lambda: next(ticks_cli, 305.0))
    train_main(["--config", str(cfg_path), "--max-wall-minutes", "5.0"])
    cli_payload = torch.load(ckpt_dir_cli / "latest.pt", map_location="cpu", weights_only=False)
    assert cli_payload["step"] == 1


def test_t4_fp16_fallback_and_ddp_batch_scaling(tmp_path: Path) -> None:
    t4_spec = GpuSpec("Tesla T4", 15 * (1024**3), (7, 5))
    tune = autotune_for_gpu(
        t4_spec,
        effective_batch_sequences=128,
        max_seq_len=1024,
        abort_on_t4=False,
        world_size=2,
    )
    assert tune.dtype == "fp16"
    assert tune.compile is False
    assert tune.grad_checkpointing is True
    assert tune.tf32 is False
    assert tune.fused_adamw is False
    assert tune.world_size == 2
    assert tune.micro_batch_size == 8
    assert tune.grad_accum_steps == 8
    assert tune.micro_batch_size * tune.grad_accum_steps * tune.world_size == 128
    assert tune.effective_batch_sequences == 128

    summary = format_autotune_summary(tune, max_seq_len=1024)
    assert "world_size=2" in summary
    assert "dtype=fp16" in summary

    assert adjust_batch_for_world_size(8, 16, world_size=2) == (8, 8)
    assert adjust_batch_for_world_size(16, 1, world_size=2) == (8, 1)

    tok = _DummyAsciiTokenizer()
    data_dir = tmp_path / "ddp_data"
    _make_dummy_dataset(data_dir, tok, max_tokens=2000)
    loader = build_dataloader(
        bin_path=data_dir / "train.bin",
        dtype="uint16",
        seq_len=16,
        batch_size=2,
        shuffle=True,
        distributed=True,
        rank=0,
        world_size=2,
        seed=42,
    )
    assert isinstance(loader.sampler, DistributedSampler)
    assert loader.sampler.num_replicas == 2
    assert loader.sampler.rank == 0


def test_metrics_jsonl_written_by_train_and_sft(tmp_path: Path) -> None:
    tok = _DummyAsciiTokenizer()
    data_dir = tmp_path / "data"
    ckpt_dir = tmp_path / "pretrain_ckpts"
    staging_dir = tmp_path / "staging"
    _make_dummy_dataset(data_dir, tok)

    cfg = _base_train_cfg(data_dir, ckpt_dir, staging_dir)
    cfg["train"]["max_steps"] = 2
    cfg["train"]["log_interval"] = 1
    cfg["train"]["eval_interval"] = 2
    train(cfg, tokenizer=tok)

    metrics_file = ckpt_dir / "metrics.jsonl"
    assert metrics_file.is_file()
    entries = [
        json.loads(line)
        for line in metrics_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    train_entries = [e for e in entries if e["event"] == "train"]
    eval_entries = [e for e in entries if e["event"] == "eval"]
    assert len(train_entries) == 2
    assert len(eval_entries) == 1
    for entry in train_entries:
        for field in ("step", "loss", "lr", "grad_norm", "tok_per_sec", "elapsed_sec", "eta_sec"):
            assert field in entry
            assert entry[field] is not None
    assert "val_loss" in eval_entries[0] and "ppl" in eval_entries[0]

    # Verify SFT also writes metrics.jsonl with sft_train and sft_eval records.
    ja_tok_dir = tmp_path / "ja_tok"
    ja_corpus = [
        "日本には春、夏、秋、冬の四季があります。",
        "人工知能は多様な分野で活用されています。",
        "東京は日本の首都であり、文化と技術が集まっています。",
    ] * 15
    train_bpe_tokenizer(
        ja_corpus,
        output_dir=ja_tok_dir,
        vocab_size=320,
        min_frequency=1,
        show_progress=False,
    )
    ja_tok = AutoTokenizer.from_pretrained(str(ja_tok_dir))

    sft_pretrain_dir = tmp_path / "sft_base"
    sft_model = SmallLM(
        ModelConfig(
            vocab_size=len(ja_tok),
            d_model=32,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            mlp_hidden_dim=64,
            max_seq_len=64,
        )
    )
    sft_opt = configure_optimizer(sft_model, 1e-3, 0.01, 0.9, 0.95, device_type="cpu")
    sft_scaler = _make_grad_scaler(torch.device("cpu"), torch.float32)
    base_ckpt = save_checkpoint(
        sft_pretrain_dir,
        step=5,
        tokens_seen=500,
        raw_model=sft_model,
        optimizer=sft_opt,
        scaler=sft_scaler,
        config={"data": {"tokenizer_name": str(ja_tok_dir)}},
        staging_dir=None,
        save_step_copy=False,
    )

    sft_ckpt_dir = tmp_path / "sft_ckpts"
    sft_records = [
        {"instruction": "日本の四季を教えて。", "input": "", "output": "春夏秋冬の四つの季節があります。"},
        {"instruction": "AIとは何ですか。", "input": "", "output": "人工知能のことです。"},
        {"instruction": "東京の特徴は？", "input": "", "output": "日本の首都で大きな都市です。"},
        {"instruction": "一言で挨拶してください。", "input": "", "output": "こんにちは！"},
    ]
    sft_cfg = {
        "seed": 42,
        "sft": {"init_from": str(base_ckpt)},
        "data": {
            "tokenizer_name": str(ja_tok_dir),
            "val_ratio": 0.25,
            "max_seq_len": 64,
        },
        "train": {
            "device": "cpu",
            "dtype": "fp32",
            "compile": False,
            "grad_checkpointing": False,
            "micro_batch_size": 2,
            "grad_accum_steps": 1,
            "max_steps": 1,
            "learning_rate": 5e-4,
            "min_lr": 1e-4,
            "warmup_steps": 1,
            "weight_decay": 0.01,
            "beta1": 0.9,
            "beta2": 0.95,
            "grad_clip": 1.0,
            "num_workers": 0,
            "log_interval": 1,
            "eval_interval": 1,
            "eval_steps": 1,
            "sample_interval": 0,
            "save_interval": 1,
            "keep_last_checkpoints": 2,
            "checkpoint_dir": str(sft_ckpt_dir),
            "auto_resume": False,
        },
        "sampling": {"prompts": []},
    }
    sft_train(sft_cfg, records=sft_records, tokenizer=ja_tok)

    sft_metrics = sft_ckpt_dir / "metrics.jsonl"
    assert sft_metrics.is_file()
    sft_entries = [
        json.loads(line)
        for line in sft_metrics.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert any(e["event"] == "sft_train" and "eta_sec" in e for e in sft_entries)
    assert any(e["event"] == "sft_eval" and "val_loss" in e for e in sft_entries)


def test_hf_sync_mocked_download_upload_and_nonfatal_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Disabled when HF_TOKEN is unset.
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert not is_hf_sync_enabled("user/repo")
    assert not is_hf_sync_enabled(None, token="hf_dummy")

    monkeypatch.setenv("HF_TOKEN", "hf_dummy_test_token")
    assert is_hf_sync_enabled("user/ja-100m-anneal")

    # Prepare a remote checkpoint file to serve from mocked hf_hub_download.
    remote_store = tmp_path / "remote_hub"
    remote_ckpt, _ = _save_tiny_checkpoint(remote_store, step=3, tokens_seen=96)

    download_calls: list[dict[str, Any]] = []
    upload_calls: list[dict[str, Any]] = []
    create_calls: list[dict[str, Any]] = []
    fail_uploads = {"flag": False}

    def _fake_download(**kwargs: Any) -> str:
        download_calls.append(kwargs)
        return str(remote_ckpt)

    class _FakeHfApi:
        def __init__(self, token: str | None = None) -> None:
            self.token = token

        def create_repo(self, **kwargs: Any) -> None:
            create_calls.append(kwargs)

        def upload_file(self, **kwargs: Any) -> None:
            upload_calls.append(kwargs)
            if fail_uploads["flag"]:
                raise RuntimeError("Simulated HF Hub network outage")

    monkeypatch.setattr("src.hf_sync.hf_hub_download", _fake_download)
    monkeypatch.setattr("src.hf_sync.HfApi", _FakeHfApi)

    # Direct helper checks.
    dl_dir = tmp_path / "direct_dl"
    dl_path = download_latest_checkpoint_from_hf("user/ja-100m-anneal", dl_dir)
    assert dl_path == dl_dir / "latest.pt"
    assert dl_path.is_file()
    assert upload_checkpoint_to_hf("user/ja-100m-anneal", dl_path) is True
    assert create_calls[-1]["private"] is True
    assert create_calls[-1]["exist_ok"] is True
    assert upload_calls[-1]["path_in_repo"] == "latest.pt"

    # Integration inside train(): startup HF resume + periodic upload + final upload.
    download_calls.clear()
    upload_calls.clear()
    create_calls.clear()

    tok = _DummyAsciiTokenizer()
    data_dir = tmp_path / "data"
    ckpt_dir = tmp_path / "empty_local_ckpts"
    staging_dir = tmp_path / "staging"
    _make_dummy_dataset(data_dir, tok)

    cfg = _base_train_cfg(data_dir, ckpt_dir, staging_dir)
    cfg["train"]["max_steps"] = 5
    cfg["train"]["save_interval"] = 1000
    cfg["train"]["save_interval_minutes"] = 0.0
    cfg["train"]["hf_repo_id"] = "user/ja-100m-anneal"
    cfg["train"]["hf_upload_interval_minutes"] = 20.0  # 1200s

    # Ticks: init=0.0, step4=1250.0 (>=1200 -> periodic save+upload), reset=1250.0, step5=1300.0 (<1200 -> final upload)
    ticks = iter([0.0, 1250.0, 1250.0, 1300.0, 1300.0])
    monkeypatch.setattr("src.train.time.monotonic", lambda: next(ticks, 1300.0))

    res = train(cfg, tokenizer=tok)
    assert res["start_step"] == 3
    assert res["final_step"] == 5
    assert len(download_calls) == 1
    assert len(upload_calls) == 2  # periodic step 4 + final step 5
    assert all(call["path_in_repo"] == "latest.pt" for call in upload_calls)

    # Non-fatal failure check: upload error must NOT crash training.
    fail_uploads["flag"] = True
    cfg["train"]["max_steps"] = 6
    cfg["train"]["hf_upload_interval_minutes"] = 0.0
    res_after_err = train(cfg, tokenizer=tok)
    assert res_after_err["start_step"] == 5
    assert res_after_err["final_step"] == 6

    # KeyboardInterrupt emergency save + HF Hub upload check.
    fail_uploads["flag"] = False
    upload_calls.clear()
    orig_forward = SmallLM.forward
    fwd_calls = {"n": 0}

    def _interrupt_step8(self: SmallLM, input_ids: torch.Tensor, targets: torch.Tensor | None = None):
        fwd_calls["n"] += 1
        if targets is not None and fwd_calls["n"] == 2:
            raise KeyboardInterrupt("Simulated Kaggle interrupt")
        return orig_forward(self, input_ids, targets)

    monkeypatch.setattr(SmallLM, "forward", _interrupt_step8)
    cfg["train"]["max_steps"] = 10
    with pytest.raises(KeyboardInterrupt):
        train(cfg, tokenizer=tok)
    monkeypatch.setattr(SmallLM, "forward", orig_forward)
    assert len(upload_calls) == 1
    assert "Emergency" in upload_calls[0]["commit_message"]
    assert torch.load(ckpt_dir / "latest.pt", map_location="cpu", weights_only=False)["step"] == 7


def test_prepare_anneal_data_mixing_ratios_and_dialogue_format(tmp_path: Path) -> None:
    magpie_row = {
        "id": "row-1",
        "conversations": [
            {"role": "user", "content": "日本の首都はどこですか？"},
            {"role": "assistant", "content": "日本の首都は東京です。"},
        ],
    }
    chat_formatted = format_dialogue_record(magpie_row, use_chat_tokens=True)
    assert (
        chat_formatted
        == f"{USER_TOKEN}日本の首都はどこですか？{EOS_TOKEN}{ASSISTANT_TOKEN}日本の首都は東京です。"
    )

    plain_formatted = format_dialogue_record(magpie_row, use_chat_tokens=False)
    assert (
        plain_formatted
        == "ユーザー: 日本の首都はどこですか？\nアシスタント: 日本の首都は東京です。"
    )

    tok = _DummyAsciiTokenizer()
    # Intentionally distinct document lengths across sources to verify token-level ratio control.
    general_docs = ["general replay text about daily life and news in Japan. " * 2] * 300
    wiki_docs = ["encyclopedia article explaining science history and geography in detail. " * 6] * 120
    dialogue_rows = [
        {
            "conversations": [
                {"role": "user", "content": "What is AI?"},
                {"role": "assistant", "content": "AI stands for artificial intelligence."},
            ]
        }
    ] * 400
    dialogue_docs = [
        text
        for row in dialogue_rows
        if (text := format_dialogue_record(row, use_chat_tokens=False)) is not None
    ]

    out_dir = tmp_path / "anneal_data"
    meta = prepare_mixed_tokens(
        sources=[
            MixSource(name="general", ratio=0.4, iter_factory=lambda: iter(general_docs)),
            MixSource(name="wikipedia", ratio=0.3, iter_factory=lambda: iter(wiki_docs)),
            MixSource(name="dialogue", ratio=0.3, iter_factory=lambda: iter(dialogue_docs)),
        ],
        tokenizer=tok,
        output_dir=out_dir,
        max_tokens=12_000,
        val_ratio=0.05,
        seed=42,
        chunk_size=512,
    )

    assert (out_dir / "train.bin").is_file()
    assert (out_dir / "val.bin").is_file()
    assert (out_dir / "meta.json").is_file()
    assert meta["train_tokens"] + meta["val_tokens"] == 12_000
    assert (out_dir / "train.bin").stat().st_size == meta["train_tokens"] * 2
    assert (out_dir / "val.bin").stat().st_size == meta["val_tokens"] * 2

    mix = meta["mixture"]
    assert abs(mix["general"]["actual_ratio"] - 0.40) <= 0.05
    assert abs(mix["wikipedia"]["actual_ratio"] - 0.30) <= 0.05
    assert abs(mix["dialogue"]["actual_ratio"] - 0.30) <= 0.05


def test_kaggle_config_and_streaming_notebooks() -> None:
    cfg = load_yaml_config(_REPO_ROOT / "configs/kaggle_ja_100m_anneal_t4x2.yaml")
    with torch.device("meta"):
        model = SmallLM(ModelConfig.from_dict(cfg["model"]))
    params = model.num_parameters()
    assert 98_000_000 <= params <= 120_000_000

    assert cfg["train"]["auto_gpu"] is True
    assert cfg["train"]["abort_on_t4"] is False
    assert cfg["train"]["dtype"] == "fp16"
    assert cfg["train"]["compile"] is False
    assert cfg["train"]["grad_checkpointing"] is True
    assert cfg["train"]["learning_rate"] == pytest.approx(1.0e-4)
    assert cfg["train"]["min_lr"] == pytest.approx(1.0e-5)
    assert cfg["train"]["target_tokens"] == 300_000_000
    assert cfg["train"]["save_interval_minutes"] == pytest.approx(10.0)
    assert cfg["train"]["max_wall_minutes"] == pytest.approx(660.0)

    colab_nb = json.loads(
        (_REPO_ROOT / "notebooks/02_train_ja_100m_gpu.ipynb").read_text(encoding="utf-8")
    )
    kaggle_nb = json.loads(
        (_REPO_ROOT / "notebooks/03_anneal_kaggle_t4x2.ipynb").read_text(encoding="utf-8")
    )
    assert colab_nb["nbformat"] == 4
    assert kaggle_nb["nbformat"] == 4

    colab_src = "\n".join("".join(c["source"]) for c in colab_nb["cells"])
    kaggle_src = "\n".join("".join(c["source"]) for c in kaggle_nb["cells"])

    for src in (colab_src, kaggle_src):
        assert "PYTHONUNBUFFERED" in src
        assert "subprocess.Popen" in src
        assert "bufsize=1" in src

    assert "HF_TOKEN" in kaggle_src
    assert "UserSecretsClient" in kaggle_src
    assert "prepare_anneal_data.py" in kaggle_src
    assert "torchrun" in kaggle_src
    assert "--nproc_per_node" in kaggle_src
    assert "kaggle_ja_100m_anneal_t4x2.yaml" in kaggle_src
    assert "/kaggle/working" in kaggle_src
