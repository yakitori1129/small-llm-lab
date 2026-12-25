from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import AutoTokenizer

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.chat import generate_reply
from src.config import find_latest_checkpoint, load_yaml_config, resolve_max_wall_minutes
from src.eval_ja import evaluate_checkpoint
from src.generate import load_model_from_checkpoint
from src.hf_sync import squash_hf_repo_history, upload_progress_json_to_hf
from src.model import (
    MHCConnection,
    ModelConfig,
    SmallLM,
    sinkhorn_knopp_doubly_stochastic,
)
from src.prepare_data import prepare_tokens_from_iterator
from src.sft import sft_train
from src.train import _make_grad_scaler, configure_optimizer, save_checkpoint, train
from src.train_tpu import (
    compute_tpu_batch_plan,
    run_tpu_training,
    save_tpu_checkpoint,
)
from src.train_tokenizer import train_bpe_tokenizer
from src.web_chat import stream_reply_tokens

_JA_CORPUS = [
    "日本の四季には春、夏、秋、冬があり、それぞれに美しい自然の風景があります。",
    "人工知能とは、人間の知能や学習能力をコンピュータで再現しようとする技術です。",
    "東京は日本の首都であり、伝統的な神社仏閣と現代的な高層ビルが共存しています。",
    "事前学習では大量のテキストから次のトークンを予測することで言語構造を学びます。",
    "丁寧な説明と簡潔な回答を心がけることで、使いやすい対話システムを構築できます。",
]


def _build_mini_ja_tokenizer(tok_dir: Path, vocab_size: int = 320):
    train_bpe_tokenizer(
        _JA_CORPUS * 10,
        output_dir=tok_dir,
        vocab_size=vocab_size,
        min_frequency=1,
        show_progress=False,
    )
    return AutoTokenizer.from_pretrained(str(tok_dir))


def test_mhc_sinkhorn_doubly_stochastic_and_gradients() -> None:
    torch.manual_seed(0)
    raw = torch.randn(4, 4, requires_grad=True)
    proj = sinkhorn_knopp_doubly_stochastic(raw, num_iters=10)
    assert proj.dtype == torch.float32
    assert (proj >= 0.0).all()
    assert torch.allclose(proj.sum(dim=-1), torch.ones(4), atol=1e-4)
    assert torch.allclose(proj.sum(dim=-2), torch.ones(4), atol=1e-4)

    loss = (proj * torch.arange(16, dtype=torch.float32).reshape(4, 4)).sum()
    loss.backward()
    assert raw.grad is not None and torch.isfinite(raw.grad).all()
    assert raw.grad.abs().sum().item() > 0.0

    # Check MHCConnection near-identity initialization and bf16 safety.
    conn = MHCConnection(num_streams=4, sinkhorn_iters=10)
    h_pre, h_post, h_res = conn.get_matrices()
    assert torch.allclose(h_pre.sum(), torch.tensor(1.0), atol=1e-5)
    assert torch.allclose(h_post, torch.ones(4), atol=1e-5)
    assert torch.allclose(h_res.sum(dim=-1), torch.ones(4), atol=1e-4)
    assert torch.allclose(h_res.sum(dim=-2), torch.ones(4), atol=1e-4)
    assert (torch.diag(h_res) > 0.85).all()

    streams = torch.randn(2, 5, 4, 16, dtype=torch.bfloat16)
    sub_in = conn.read(streams)
    assert sub_in.shape == (2, 5, 16)
    assert sub_in.dtype == torch.bfloat16
    out = conn.write(streams, sub_in)
    assert out.shape == (2, 5, 4, 16)
    assert out.dtype == torch.bfloat16
    out.float().sum().backward()
    assert conn.h_pre_logits.grad is not None and torch.isfinite(conn.h_pre_logits.grad).all()
    assert conn.h_post_logits.grad is not None and torch.isfinite(conn.h_post_logits.grad).all()
    assert conn.h_res_logits.grad is not None and torch.isfinite(conn.h_res_logits.grad).all()


@pytest.mark.parametrize("grad_ckpt", [False, True])
def test_gen2_mhc_qknorm_gated_attn_mtp_forward_backward_generate(grad_ckpt: bool) -> None:
    torch.manual_seed(42)
    cfg = ModelConfig(
        vocab_size=128,
        d_model=32,
        n_layers=3,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden_dim=64,
        max_seq_len=32,
        tie_word_embeddings=True,
        use_mhc=True,
        mhc_num_streams=4,
        mhc_sinkhorn_iters=10,
        use_qk_norm=True,
        use_gated_attention=True,
        num_mtp_heads=1,
        mtp_loss_weight=0.3,
    )
    model = SmallLM(cfg)
    model.set_gradient_checkpointing(grad_ckpt)

    # Confirm QK-Norm and Gated Attention bias initialization (1.0 -> sigmoid ≈ 0.73).
    assert hasattr(model.layers[0].attn, "q_norm")
    assert hasattr(model.layers[0].attn, "k_norm")
    assert hasattr(model.layers[0].attn, "attn_gate")
    assert torch.allclose(model.layers[0].attn.attn_gate.bias, torch.ones(32))
    assert model.mhc_merge is not None

    hook_calls = 0

    def _mtp_hook(_m: Any, _inp: Any, _out: Any) -> None:
        nonlocal hook_calls
        hook_calls += 1

    handle = model.mtp_heads[0].register_forward_hook(_mtp_hook)
    try:
        x = torch.randint(0, 128, (2, 12))
        y = torch.randint(0, 128, (2, 12))

        model.train()
        logits, loss = model(x, y)
        assert logits.shape == (2, 12, 128)
        assert loss is not None and torch.isfinite(loss)
        assert hook_calls >= 1
        comp = model._last_loss_components
        assert comp["mtp_loss"] > 0.0
        assert loss.item() == pytest.approx(
            comp["main_loss"] + 0.3 * comp["mtp_loss"], rel=1e-5, abs=1e-6
        )

        loss.backward()
        assert model.layers[0].attn.q_norm.weight.grad is not None
        assert model.layers[0].attn.k_norm.weight.grad is not None
        assert model.layers[0].attn.attn_gate.weight.grad is not None
        assert model.layers[0].mhc_attn.h_res_logits.grad is not None
        assert model.mhc_merge.merge_logits.grad is not None
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in model.mtp_heads[0].parameters()
        )

        hook_calls = 0
        model.eval()
        with torch.no_grad():
            gen = model.generate(x[:, :4], max_new_tokens=5, temperature=0.0)
        assert gen.shape == (2, 9)
        assert hook_calls == 0
    finally:
        handle.remove()


def test_ja_300m_v2_config_and_batch_plan() -> None:
    cfg = load_yaml_config(_REPO_ROOT / "configs/ja_300m_v2_calm3_pretrain.yaml")
    mcfg = ModelConfig.from_dict(cfg["model"])

    assert mcfg.vocab_size == 65024
    assert mcfg.vocab_size <= 65535  # uint16 memmap compatible
    assert mcfg.use_mhc is True
    assert mcfg.mhc_num_streams == 4
    assert mcfg.use_qk_norm is True
    assert mcfg.use_gated_attention is True
    assert mcfg.num_mtp_heads == 1
    assert mcfg.mtp_loss_weight == pytest.approx(0.3)

    with torch.device("meta"):
        model = SmallLM(mcfg)
    total_params = model.num_parameters(non_embedding=False)
    active_inf = model.num_active_parameters(non_embedding=False, include_mtp=False)
    assert 290_000_000 <= total_params <= 340_000_000
    assert 280_000_000 <= active_inf <= 330_000_000

    assert cfg["data"]["tokenizer_name"] == "cyberagent/calm3-22b-chat"
    assert cfg["train"]["optimizer"] == "adamw"
    assert cfg["train"]["target_tokens"] == 3_000_000_000
    eff_seqs = cfg["train"]["micro_batch_size"] * cfg["train"]["grad_accum_steps"]
    assert eff_seqs == 128
    assert eff_seqs * mcfg.max_seq_len == 262_144

    assert compute_tpu_batch_plan(128, world_size=8, preferred_micro_batch=8) == (8, 2)
    assert compute_tpu_batch_plan(128, world_size=1, preferred_micro_batch=8) == (8, 16)
    assert compute_tpu_batch_plan(128, world_size=8, preferred_micro_batch=16) == (16, 1)


def test_train_py_and_train_tpu_py_checkpoint_mutual_compatibility(tmp_path: Path) -> None:
    tok_dir = tmp_path / "tok"
    tok = _build_mini_ja_tokenizer(tok_dir, vocab_size=320)
    data_dir = tmp_path / "data"
    prepare_tokens_from_iterator(
        _JA_CORPUS * 25,
        tokenizer=tok,
        output_dir=data_dir,
        val_ratio=0.1,
        max_tokens=1200,
        seed=42,
        chunk_size=128,
    )

    ckpt_dir = tmp_path / "ckpts_v2"
    cfg: dict[str, Any] = {
        "seed": 42,
        "data": {"data_dir": str(data_dir), "tokenizer_name": str(tok_dir)},
        "model": {
            "vocab_size": len(tok),
            "d_model": 32,
            "n_layers": 2,
            "n_heads": 4,
            "n_kv_heads": 2,
            "mlp_hidden_dim": 64,
            "max_seq_len": 16,
            "tie_word_embeddings": True,
            "use_mhc": True,
            "mhc_num_streams": 4,
            "mhc_sinkhorn_iters": 10,
            "use_qk_norm": True,
            "use_gated_attention": True,
            "num_mtp_heads": 1,
            "mtp_loss_weight": 0.3,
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
            "max_steps": 2,
            "optimizer": "adamw",
            "learning_rate": 3e-4,
            "min_lr": 3e-5,
            "warmup_steps": 1,
            "weight_decay": 0.01,
            "beta1": 0.9,
            "beta2": 0.95,
            "grad_clip": 1.0,
            "num_workers": 0,
            "log_interval": 1,
            "eval_interval": 2,
            "eval_steps": 1,
            "sample_interval": 0,
            "save_interval": 2,
            "save_interval_minutes": 0.0,
            "local_ckpt_staging_dir": str(tmp_path / "staging"),
            "keep_last_checkpoints": 1,
            "checkpoint_dir": str(ckpt_dir),
            "auto_resume": True,
        },
        "sampling": {"prompts": []},
    }

    # 1. Start training in train_tpu.py (CPU simulation) -> step 0..2.
    res_tpu1 = run_tpu_training(cfg, rank=0, world_size=1, device=torch.device("cpu"), use_xla=False)
    assert res_tpu1["start_step"] == 0
    assert res_tpu1["final_step"] == 2
    latest_path = ckpt_dir / "latest.pt"
    assert latest_path.is_file()

    tpu_payload = torch.load(latest_path, map_location="cpu", weights_only=False)
    for key in (
        "step",
        "tokens_seen",
        "best_val_loss",
        "model_config",
        "model_state_dict",
        "optimizer_state_dict",
        "scaler_state_dict",
        "config",
        "rng_state",
    ):
        assert key in tpu_payload
    assert all(
        v.device.type == "cpu"
        for v in tpu_payload["model_state_dict"].values()
        if torch.is_tensor(v)
    )

    # 2. Seamlessly resume in src/train.py -> step 2..4.
    cfg["train"]["max_steps"] = 4
    cfg["train"]["save_interval"] = 4
    res_gpu = train(cfg, tokenizer=tok)
    assert res_gpu["start_step"] == 2
    assert res_gpu["final_step"] == 4

    # 3. Seamlessly resume back in src/train_tpu.py -> step 4..6.
    cfg["train"]["max_steps"] = 6
    cfg["train"]["save_interval"] = 6
    res_tpu2 = run_tpu_training(cfg, rank=0, world_size=1, device=torch.device("cpu"), use_xla=False)
    assert res_tpu2["start_step"] == 4
    assert res_tpu2["final_step"] == 6


def test_gen1_dense_and_moe_backward_compatibility(tmp_path: Path) -> None:
    # Simulate an older Gen-1 checkpoint dict lacking all Gen-2 config keys.
    gen1_cfg_dict = {
        "vocab_size": 128,
        "d_model": 32,
        "n_layers": 2,
        "n_heads": 4,
        "n_kv_heads": 2,
        "mlp_hidden_dim": 64,
        "max_seq_len": 32,
        "tie_word_embeddings": True,
    }
    parsed = ModelConfig.from_dict(gen1_cfg_dict)
    assert parsed.use_mhc is False
    assert parsed.use_qk_norm is False
    assert parsed.use_gated_attention is False

    m = SmallLM(parsed)
    opt = configure_optimizer(m, 1e-3, 0.01, 0.9, 0.95, device_type="cpu")
    scaler = _make_grad_scaler(torch.device("cpu"), torch.float32)
    ckpt_path = save_checkpoint(
        tmp_path / "gen1_ckpt",
        step=3,
        tokens_seen=300,
        raw_model=m,
        optimizer=opt,
        scaler=scaler,
        config={"data": {"tokenizer_name": "dummy"}},
        staging_dir=None,
        save_step_copy=False,
    )
    loaded, _ = load_model_from_checkpoint(ckpt_path, device=torch.device("cpu"))
    assert loaded.mhc_merge is None
    assert not hasattr(loaded.layers[0].attn, "q_norm")
    assert not hasattr(loaded.layers[0].attn, "attn_gate")

    moe_cfg = ModelConfig.from_dict({**gen1_cfg_dict, "use_moe": True, "num_routed_experts": 4})
    assert moe_cfg.use_mhc is False
    moe_m = SmallLM(moe_cfg)
    x = torch.randint(0, 128, (2, 8))
    logits, loss = moe_m(x, x)
    assert logits.shape == (2, 8, 128)
    assert loss is not None and torch.isfinite(loss)


def test_gen2_eval_sft_chat_web_chat_compatibility(tmp_path: Path) -> None:
    tok_dir = tmp_path / "ja_tok"
    tok = _build_mini_ja_tokenizer(tok_dir, vocab_size=320)

    cfg = ModelConfig(
        vocab_size=len(tok),
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden_dim=64,
        max_seq_len=64,
        use_mhc=True,
        mhc_num_streams=4,
        use_qk_norm=True,
        use_gated_attention=True,
        num_mtp_heads=1,
    )
    model = SmallLM(cfg)
    opt = configure_optimizer(model, 1e-3, 0.01, 0.9, 0.95, device_type="cpu")
    v2_ckpt = save_tpu_checkpoint(
        tmp_path / "v2_base",
        step=5,
        tokens_seen=500,
        raw_model=model,
        optimizer=opt,
        config={"data": {"tokenizer_name": str(tok_dir)}},
        staging_dir=None,
        save_step_copy=False,
    )

    # 1. eval_ja.py
    jcqa_records = [
        {
            "question": "日本の首都は？",
            "choice0": "東京",
            "choice1": "砂漠",
            "choice2": "深海",
            "choice3": "衛星",
            "choice4": "惑星",
            "label": 0,
        }
    ]
    eval_res = evaluate_checkpoint(
        v2_ckpt,
        name="ja_300m_v2_tiny",
        tokenizer=tok,
        device_str="cpu",
        dtype_str="fp32",
        bpb_texts=_JA_CORPUS[:2],
        jcqa_records=jcqa_records,
    )
    assert eval_res["bpb"]["bpb"] > 0.0
    assert eval_res["jcommonsenseqa"]["num_samples"] == 1

    # 2. sft.py + chat.py
    sft_dir = tmp_path / "v2_sft"
    sft_cfg = {
        "seed": 42,
        "sft": {"init_from": str(v2_ckpt)},
        "data": {
            "tokenizer_name": str(tok_dir),
            "instruction_field": "instruction",
            "input_field": "input",
            "output_field": "output",
            "val_ratio": 0.34,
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
            "optimizer": "adamw",
            "learning_rate": 3e-4,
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
            "keep_last_checkpoints": 1,
            "checkpoint_dir": str(sft_dir),
            "auto_resume": True,
        },
        "sampling": {"prompts": []},
    }
    sft_records = [
        {"instruction": "日本の四季を教えて。", "input": "", "output": "春夏秋冬の四つです。"},
        {"instruction": "東京は何の都市？", "input": "", "output": "日本の首都です。"},
        {"instruction": "AIとは？", "input": "", "output": "人工知能のことです。"},
    ]
    sft_summary = sft_train(sft_cfg, records=sft_records, tokenizer=tok)
    assert sft_summary["final_step"] == 1
    assert find_latest_checkpoint(sft_dir) is not None

    sft_model, _ = load_model_from_checkpoint(sft_dir, device=torch.device("cpu"))
    reply = generate_reply(
        sft_model,
        tokenizer=tok,
        user_message="日本の四季を教えてください。",
        max_new_tokens=5,
        temperature=0.0,
        device=torch.device("cpu"),
    )
    assert isinstance(reply, str)

    # 3. web_chat.py stream_reply_tokens (both chat and completion modes)
    for mode in ("chat", "completion"):
        chunks = list(
            stream_reply_tokens(
                sft_model,
                tok,
                "日本の四季には",
                mode=mode,
                max_new_tokens=5,
                temperature=0.5,
                seed=7,
                device=torch.device("cpu"),
            )
        )
        assert chunks[-1]["type"] == "done"
        assert chunks[-1]["mode"] == mode
        assert chunks[-1]["moe_stats"] is None


def test_hf_progress_squash_and_notebooks_06_07(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    class _FakeHfApi:
        def __init__(self, token: str | None = None) -> None:
            self.token = token

        def create_repo(self, **kwargs: Any) -> None:
            calls.append(("create_repo", kwargs))

        def upload_file(self, **kwargs: Any) -> None:
            calls.append(("upload_file", kwargs))

        def super_squash_history(self, **kwargs: Any) -> None:
            calls.append(("super_squash_history", kwargs))

    monkeypatch.setattr("src.hf_sync.HfApi", _FakeHfApi)

    ok_prog = upload_progress_json_to_hf(
        "yakit/ja-300m-v2-base",
        {"step": 120, "loss": 3.45},
        step=120,
        token="hf_dummy",
    )
    assert ok_prog is True
    assert any(
        name == "upload_file" and kw["path_in_repo"] == "progress/step_000120.json"
        for name, kw in calls
    )

    ok_sq = squash_hf_repo_history("yakit/ja-300m-v2-base", token="hf_dummy")
    assert ok_sq is True
    assert any(name == "super_squash_history" for name, _ in calls)

    nb06 = json.loads(
        (_REPO_ROOT / "notebooks/06_prepare_calm3_tokens_cpu.ipynb").read_text(encoding="utf-8")
    )
    nb07 = json.loads(
        (_REPO_ROOT / "notebooks/07_train_ja_300m_v2_universal.ipynb").read_text(encoding="utf-8")
    )
    assert nb06["nbformat"] == 4 and nb07["nbformat"] == 4

    src06 = "\n".join("".join(c["source"]) for c in nb06["cells"])
    src07 = "\n".join("".join(c["source"]) for c in nb07["cells"])

    assert "IS_COLAB = (not IS_KAGGLE)" in src06
    assert "cyberagent/calm3-22b-chat" in src06
    assert "65535" in src06
    assert "yakit/ja-300m-v2-calm3-data" in src06
    assert "--push-hf-dataset" in src06

    assert "IS_COLAB = (not IS_KAGGLE)" in src07
    assert "src/train_tpu.py" in src07
    assert "src/train.py" in src07
    assert "yakit/ja-300m-v2-base" in src07
    assert "yakit/ja-300m-v2-calm3-data" in src07
    assert "180.0" in src07
    assert "20.0" in src07
    assert "KEEP_LAST_CHECKPOINTS = 1" in src07
    assert "squash_hf_repo_history" in src07
    assert "runtime.unassign()" in src07
    assert "MAX_WALL_MINUTES = None" in src07
    assert "#@param" in src07
    assert "resolve_max_wall_minutes" in src07
    assert "630.0" in src07
    assert "500.0" in src07
    assert "--max-wall-minutes" in src07

    nb05 = json.loads(
        (_REPO_ROOT / "notebooks/05_train_moe_upcycle_universal.ipynb").read_text(encoding="utf-8")
    )
    assert nb05["nbformat"] == 4
    src05 = "\n".join("".join(c["source"]) for c in nb05["cells"])
    assert "MAX_WALL_MINUTES = None" in src05
    assert "#@param" in src05
    assert "resolve_max_wall_minutes" in src05
    assert "630.0" in src05
    assert "500.0" in src05
    assert "upload_progress_json_to_hf" in src05
    assert "squash_hf_repo_history" in src05
    assert "IS_COLAB = (not IS_KAGGLE)" in src05


def test_resolve_max_wall_minutes_colab_and_kaggle_caps() -> None:
    # Unset on Colab GPU / TPU -> unlimited (None)
    for raw in (None, "", "  ", "none", "None"):
        for is_tpu in (False, True):
            val, msg = resolve_max_wall_minutes(raw, is_kaggle=False, is_tpu=is_tpu)
            assert val is None
            assert "No wall-time limit" in msg

    # Unset on Kaggle -> safe defaults (GPU: 630, TPU: 500)
    for raw in (None, ""):
        val_gpu, msg_gpu = resolve_max_wall_minutes(raw, is_kaggle=True, is_tpu=False)
        assert val_gpu == pytest.approx(630.0)
        assert "630.0" in msg_gpu
        val_tpu, msg_tpu = resolve_max_wall_minutes(raw, is_kaggle=True, is_tpu=True)
        assert val_tpu == pytest.approx(500.0)
        assert "500.0" in msg_tpu

    # Explicit numeric on Colab GPU / TPU -> exact float
    for raw, expected in ((120, 120.0), (180.5, 180.5), ("180", 180.0)):
        for is_tpu in (False, True):
            val, msg = resolve_max_wall_minutes(raw, is_kaggle=False, is_tpu=is_tpu)
            assert val == pytest.approx(expected)
            assert f"{expected:.1f}" in msg

    # Explicit numeric below cap on Kaggle -> kept as requested
    val_k_gpu, _ = resolve_max_wall_minutes(180, is_kaggle=True, is_tpu=False)
    assert val_k_gpu == pytest.approx(180.0)
    val_k_tpu, _ = resolve_max_wall_minutes(300, is_kaggle=True, is_tpu=True)
    assert val_k_tpu == pytest.approx(300.0)

    # Explicit numeric above cap on Kaggle -> clamped with warning
    val_clamped_gpu, msg_clamped_gpu = resolve_max_wall_minutes(
        720, is_kaggle=True, is_tpu=False
    )
    assert val_clamped_gpu == pytest.approx(630.0)
    assert "WARNING" in msg_clamped_gpu and "Clamping" in msg_clamped_gpu

    val_clamped_tpu, msg_clamped_tpu = resolve_max_wall_minutes(
        600, is_kaggle=True, is_tpu=True
    )
    assert val_clamped_tpu == pytest.approx(500.0)
    assert "WARNING" in msg_clamped_tpu and "Clamping" in msg_clamped_tpu

    # Invalid values raise ValueError
    for bad in (0, -5, True, "abc", float("inf"), float("nan")):
        with pytest.raises(ValueError):
            resolve_max_wall_minutes(bad, is_kaggle=False, is_tpu=False)


def test_train_tpu_max_wall_minutes_graceful_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tok_dir = tmp_path / "tok"
    tok = _build_mini_ja_tokenizer(tok_dir, vocab_size=320)
    data_dir = tmp_path / "data"
    prepare_tokens_from_iterator(
        _JA_CORPUS * 25,
        tokenizer=tok,
        output_dir=data_dir,
        val_ratio=0.1,
        max_tokens=1200,
        seed=42,
        chunk_size=128,
    )

    ckpt_dir = tmp_path / "ckpts_wall"
    cfg: dict[str, Any] = {
        "seed": 42,
        "data": {"data_dir": str(data_dir), "tokenizer_name": str(tok_dir)},
        "model": {
            "vocab_size": len(tok),
            "d_model": 32,
            "n_layers": 2,
            "n_heads": 4,
            "n_kv_heads": 2,
            "mlp_hidden_dim": 64,
            "max_seq_len": 16,
            "tie_word_embeddings": True,
            "use_mhc": True,
            "mhc_num_streams": 4,
            "mhc_sinkhorn_iters": 10,
            "use_qk_norm": True,
            "use_gated_attention": True,
            "num_mtp_heads": 1,
            "mtp_loss_weight": 0.3,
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
            "max_steps": 5,
            "max_wall_minutes": 5.0,
            "optimizer": "adamw",
            "learning_rate": 3e-4,
            "min_lr": 3e-5,
            "warmup_steps": 1,
            "weight_decay": 0.01,
            "beta1": 0.9,
            "beta2": 0.95,
            "grad_clip": 1.0,
            "num_workers": 0,
            "log_interval": 1,
            "eval_interval": 5,
            "eval_steps": 1,
            "sample_interval": 0,
            "save_interval": 5,
            "save_interval_minutes": 0.0,
            "local_ckpt_staging_dir": str(tmp_path / "staging"),
            "keep_last_checkpoints": 1,
            "checkpoint_dir": str(ckpt_dir),
            "auto_resume": False,
        },
        "sampling": {"prompts": []},
    }

    calls = {"n": 0}

    def _fake_monotonic() -> float:
        calls["n"] += 1
        # First call sets init_mono = 100.0; subsequent calls jump past 300s limit.
        return 100.0 if calls["n"] == 1 else 450.0

    monkeypatch.setattr("src.train_tpu.time.monotonic", _fake_monotonic)

    res = run_tpu_training(cfg, rank=0, world_size=1, device=torch.device("cpu"), use_xla=False)
    assert res["exit_reason"] == "max_wall_minutes"
    assert res["final_step"] < 5
    assert (ckpt_dir / "latest.pt").is_file()

