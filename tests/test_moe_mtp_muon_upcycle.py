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
from src.config import find_latest_checkpoint, load_yaml_config
from src.eval_ja import format_comparison_table, load_eval_results, main as eval_ja_main
from src.generate import load_model_from_checkpoint
from src.hf_sync import download_token_dataset_from_hf, upload_token_dataset_to_hf
from src.model import MLP, ModelConfig, MoEMLP, SmallLM
from src.optim import (
    MuonAdamW,
    is_muon_candidate,
    partition_muon_adamw_parameters,
    zeropower_via_newtonschulz5,
)
from src.prepare_anneal_data import MixSource, prepare_mixed_tokens
from src.prepare_data import prepare_tokens_from_iterator
from src.sft import sft_train
from src.train import _make_grad_scaler, configure_optimizer, save_checkpoint, train
from src.train_tokenizer import train_bpe_tokenizer
from src.upcycle import compute_auto_routed_scale, main as upcycle_main, upcycle_dense_to_moe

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


def _save_dense_checkpoint(
    ckpt_dir: Path,
    *,
    vocab_size: int = 128,
    d_model: int = 32,
    n_layers: int = 3,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    mlp_hidden_dim: int = 64,
    max_seq_len: int = 32,
    tokenizer_name: str = "dummy",
    seed: int = 42,
) -> tuple[Path, SmallLM]:
    torch.manual_seed(seed)
    cfg = ModelConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        mlp_hidden_dim=mlp_hidden_dim,
        max_seq_len=max_seq_len,
    )
    model = SmallLM(cfg)
    opt = configure_optimizer(model, 1e-3, 0.01, 0.9, 0.95, device_type="cpu")
    scaler = _make_grad_scaler(torch.device("cpu"), torch.float32)
    path = save_checkpoint(
        checkpoint_dir=ckpt_dir,
        step=10,
        tokens_seen=1024,
        raw_model=model,
        optimizer=opt,
        scaler=scaler,
        config={"seed": seed, "data": {"tokenizer_name": tokenizer_name}},
        staging_dir=None,
        save_step_copy=False,
    )
    model.eval()
    return path, model


def test_300m_a100m_config_and_upcycle_param_counts() -> None:
    cfg = load_yaml_config(_REPO_ROOT / "configs/ja_300m_a100m_moe_upcycle.yaml")
    model_cfg = ModelConfig.from_dict(cfg["model"])

    with torch.device("meta"):
        model = SmallLM(model_cfg)

    total_params = model.num_parameters(non_embedding=False)
    active_inf_params = model.num_active_parameters(non_embedding=False, include_mtp=False)
    active_non_emb_params = model.num_active_parameters(non_embedding=True, include_mtp=False)

    assert 280_000_000 <= total_params <= 320_000_000
    assert 100_000_000 <= active_non_emb_params <= 125_000_000
    assert 100_000_000 <= active_inf_params <= 135_000_000
    assert isinstance(model.layers[0].mlp, MLP)
    assert all(isinstance(layer.mlp, MoEMLP) for layer in model.layers[1:])
    assert len(model.mtp_heads) == 1

    assert cfg["train"]["optimizer"] == "muon_adamw"
    assert cfg["train"]["target_tokens"] == 1_000_000_000
    assert cfg["train"]["auto_gpu"] is True
    assert cfg["train"]["save_interval_minutes"] == pytest.approx(10.0)
    assert cfg["train"]["hf_upload_interval_minutes"] == pytest.approx(20.0)


def test_drop_upcycling_zero_drop_equivalence_and_partial_reinit(tmp_path: Path) -> None:
    dense_ckpt, dense_model = _save_dense_checkpoint(tmp_path / "dense_ckpt")

    assert compute_auto_routed_scale(0.5, 1, 2, 0.0) == pytest.approx(1.0)
    assert compute_auto_routed_scale(0.5, 1, 2, 0.3) == pytest.approx(1.084652)

    moe_zero, zero_payload = upcycle_dense_to_moe(
        dense_ckpt,
        drop_ratio=0.0,
        routed_scaling_factor="auto",
        num_mtp_heads=1,
    )
    moe_zero.eval()

    assert isinstance(moe_zero.layers[0].mlp, MLP)
    assert isinstance(moe_zero.layers[1].mlp, MoEMLP)
    assert isinstance(moe_zero.layers[2].mlp, MoEMLP)
    assert zero_payload["step"] == 0
    assert zero_payload["tokens_seen"] == 0
    assert moe_zero.num_parameters() > dense_model.num_parameters()
    expected_active = dense_model.num_parameters() + sum(
        moe.shared_experts[0].gate_proj.weight.numel() * 3 + moe.router.weight.numel()
        for layer in moe_zero.layers[1:]
        for moe in [layer.mlp]
        if isinstance(moe, MoEMLP)
    )
    assert moe_zero.num_active_parameters(include_mtp=False) == expected_active

    x = torch.randint(0, 128, (2, 12))
    with torch.no_grad():
        dense_logits, _ = dense_model(x)
        moe_logits, _ = moe_zero(x)
    assert torch.allclose(moe_logits, dense_logits, atol=1e-4, rtol=1e-4)

    # Verify CLI creates a valid Drop-Upcycled checkpoint with ~30% re-initialized routed channels.
    out_ckpt = tmp_path / "moe_upcycled" / "init.pt"
    upcycle_main(
        [
            "--input",
            str(dense_ckpt),
            "--output",
            str(out_ckpt),
            "--drop-ratio",
            "0.3",
            "--seed",
            "7",
        ]
    )
    assert out_ckpt.is_file()
    loaded = torch.load(out_ckpt, map_location="cpu", weights_only=False)
    assert loaded["step"] == 0
    assert loaded["tokens_seen"] == 0
    assert loaded["model_config"]["use_moe"] is True
    assert loaded["model_config"]["num_mtp_heads"] == 1
    assert loaded["model_config"]["routed_scaling_factor"] == pytest.approx(
        compute_auto_routed_scale(0.5, 1, 2, 0.3)
    )

    moe_drop = SmallLM(ModelConfig.from_dict(loaded["model_config"]))
    moe_drop.load_state_dict(loaded["model_state_dict"], strict=True)

    src_l1_mlp = dense_model.layers[1].mlp
    dst_l1_moe = moe_drop.layers[1].mlp
    assert isinstance(src_l1_mlp, MLP)
    assert isinstance(dst_l1_moe, MoEMLP)
    d_e = dst_l1_moe.expert_hidden_dim
    assert torch.equal(
        dst_l1_moe.shared_experts[0].gate_proj.weight,
        src_l1_mlp.gate_proj.weight[:d_e],
    )

    src_second_half = src_l1_mlp.gate_proj.weight[d_e : 2 * d_e]
    routed0_gate = dst_l1_moe.routed_experts[0].gate_proj.weight
    unchanged_rows = (routed0_gate == src_second_half).all(dim=1).sum().item()
    expected_dropped = round(0.3 * d_e)
    assert unchanged_rows == d_e - expected_dropped


@pytest.mark.parametrize("grad_ckpt", [False, True])
def test_moe_shared_expert_alf_lb_ddp_zero_token_safety_and_z_loss(grad_ckpt: bool) -> None:
    torch.manual_seed(11)
    cfg = ModelConfig(
        vocab_size=64,
        d_model=16,
        n_layers=2,
        n_heads=2,
        n_kv_heads=2,
        mlp_hidden_dim=32,
        max_seq_len=16,
        use_moe=True,
        moe_start_layer=1,
        num_shared_experts=1,
        num_routed_experts=8,
        moe_top_k=2,
        moe_expert_ffn_mult=0.5,
        routed_scaling_factor=1.08,
        alf_lb_bias_lr=0.1,
        router_z_loss_coef=1e-2,
        num_mtp_heads=0,
    )
    model = SmallLM(cfg)
    model.set_gradient_checkpointing(grad_ckpt)

    moe = model.layers[1].mlp
    assert isinstance(moe, MoEMLP)
    assert moe.expert_bias.requires_grad is False

    # Force 100% of tokens to experts 0 and 1, leaving experts 2..7 with 0 tokens.
    # Start from a zero-mean bias vector so zero-mean centering preserves update directions.
    with torch.no_grad():
        moe.router.weight.zero_()
        moe.expert_bias.copy_(torch.tensor([6.0, 6.0, -2.0, -2.0, -2.0, -2.0, -2.0, -2.0]))

    x = torch.randint(0, 64, (2, 10))
    y = torch.randint(0, 64, (2, 10))

    model.train()
    model.reset_moe_stats()
    _, loss = model(x, y)
    assert loss is not None
    assert model._last_loss_components["router_z_loss"] > 0.0

    loss.backward()
    assert moe.expert_bias.grad is None
    assert moe.router.weight.grad is not None and torch.isfinite(moe.router.weight.grad).all()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in moe.shared_experts[0].parameters())

    # DDP safety: even zero-token experts (2..7) must have non-None zero gradients.
    for idx in range(8):
        for p in moe.routed_experts[idx].parameters():
            assert p.grad is not None
            assert torch.isfinite(p.grad).all()
            if idx >= 2:
                assert p.grad.abs().sum().item() == 0.0

    bias_before = moe.expert_bias.clone()
    stats = model.update_expert_biases()
    bias_after = moe.expert_bias.clone()

    assert stats["moe_load_imbalance"] > 1.0
    assert (bias_after[:2] < bias_before[:2]).all()
    assert (bias_after[2:] > bias_before[2:]).all()
    assert abs(float(bias_after.mean().item())) < 1e-5

    # Eval mode must not emit Z-loss or modify expert biases.
    model.eval()
    model.reset_moe_stats()
    with torch.no_grad():
        _, eval_loss = model(x, y)
    assert eval_loss is not None
    assert model._last_loss_components["router_z_loss"] == 0.0
    model.update_expert_biases()
    assert torch.equal(moe.expert_bias, bias_after)


@pytest.mark.parametrize("grad_ckpt", [False, True])
def test_mtp_loss_and_eval_mode_bypass(grad_ckpt: bool) -> None:
    torch.manual_seed(19)
    cfg = ModelConfig(
        vocab_size=64,
        d_model=16,
        n_layers=2,
        n_heads=2,
        n_kv_heads=2,
        mlp_hidden_dim=32,
        max_seq_len=16,
        use_moe=True,
        moe_start_layer=1,
        num_shared_experts=1,
        num_routed_experts=4,
        moe_top_k=2,
        moe_expert_ffn_mult=0.5,
        router_z_loss_coef=0.0,
        num_mtp_heads=1,
        mtp_loss_weight=0.3,
    )
    model = SmallLM(cfg)
    model.set_gradient_checkpointing(grad_ckpt)

    hook_calls = 0

    def _mtp_hook(_mod: Any, _inp: Any, _out: Any) -> None:
        nonlocal hook_calls
        hook_calls += 1

    handle = model.mtp_heads[0].register_forward_hook(_mtp_hook)
    try:
        x = torch.randint(0, 64, (2, 10))
        y = torch.randint(0, 64, (2, 10))

        model.train()
        model.reset_moe_stats()
        _, train_loss = model(x, y)
        assert train_loss is not None
        assert hook_calls >= 1

        comp = model._last_loss_components
        assert comp["mtp_loss"] > 0.0
        assert train_loss.item() == pytest.approx(
            comp["main_loss"] + 0.3 * comp["mtp_loss"],
            rel=1e-5,
            abs=1e-6,
        )

        train_loss.backward()
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in model.mtp_heads[0].parameters()
        )

        hook_calls = 0
        model.eval()
        with torch.no_grad():
            _, eval_loss = model(x, y)
            out_ids = model.generate(x[:, :3], max_new_tokens=3, temperature=0.0)
        assert eval_loss is not None
        assert model._last_loss_components["mtp_loss"] == 0.0
        assert out_ids.shape == (2, 6)
        assert hook_calls == 0
    finally:
        handle.remove()


def test_muon_adamw_partition_ns5_step_and_resume(tmp_path: Path) -> None:
    torch.manual_seed(5)
    for shape in ((24, 12), (12, 24)):
        g = torch.randn(*shape)
        orth = zeropower_via_newtonschulz5(g, steps=5)
        assert orth.shape == shape
        assert torch.isfinite(orth).all()
        svals = torch.linalg.svdvals(orth)
        assert float(svals.max().item()) <= 1.5
        assert float(svals.min().item()) >= 0.4

    cfg = ModelConfig(
        vocab_size=64,
        d_model=16,
        n_layers=2,
        n_heads=2,
        n_kv_heads=2,
        mlp_hidden_dim=32,
        max_seq_len=16,
        tie_word_embeddings=True,
        use_moe=True,
        moe_start_layer=1,
        num_shared_experts=1,
        num_routed_experts=4,
        moe_top_k=2,
        moe_expert_ffn_mult=0.5,
        num_mtp_heads=1,
    )
    model = SmallLM(cfg)
    assert not is_muon_candidate("tok_embeddings.weight", model.tok_embeddings.weight)
    assert not is_muon_candidate("layers.1.mlp.router.weight", model.layers[1].mlp.router.weight)
    assert not is_muon_candidate("norm.weight", model.norm.weight)
    assert is_muon_candidate("layers.0.attn.wq.weight", model.layers[0].attn.wq.weight)
    assert is_muon_candidate(
        "layers.1.mlp.routed_experts.0.gate_proj.weight",
        model.layers[1].mlp.routed_experts[0].gate_proj.weight,
    )

    groups = partition_muon_adamw_parameters(model)
    muon_ids = {id(p) for p in groups["muon"]}
    decay_ids = {id(p) for p in groups["adamw_decay"]}
    nodecay_ids = {id(p) for p in groups["adamw_nodecay"]}
    assert id(model.tok_embeddings.weight) in decay_ids
    assert id(model.layers[1].mlp.router.weight) in decay_ids
    assert id(model.norm.weight) in nodecay_ids
    assert id(model.layers[1].mlp.shared_experts[0].down_proj.weight) in muon_ids
    assert muon_ids.isdisjoint(decay_ids)
    assert muon_ids.isdisjoint(nodecay_ids)
    assert decay_ids.isdisjoint(nodecay_ids)

    # Full end-to-end training from an upcycled checkpoint with MuonAdamW + auto_resume.
    tok_dir = tmp_path / "tok"
    tok = _build_mini_ja_tokenizer(tok_dir, vocab_size=320)
    data_dir = tmp_path / "data"
    prepare_tokens_from_iterator(
        _JA_CORPUS * 20,
        tokenizer=tok,
        output_dir=data_dir,
        val_ratio=0.1,
        max_tokens=1000,
        seed=42,
        chunk_size=128,
    )

    dense_ckpt, _ = _save_dense_checkpoint(
        tmp_path / "dense_ckpt",
        vocab_size=len(tok),
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden_dim=64,
        max_seq_len=16,
        tokenizer_name=str(tok_dir),
    )
    upcycled_ckpt = tmp_path / "upcycled.pt"
    upcycle_main(["--input", str(dense_ckpt), "--output", str(upcycled_ckpt), "--drop-ratio", "0.3"])
    up_payload = torch.load(upcycled_ckpt, map_location="cpu", weights_only=False)

    ckpt_dir = tmp_path / "moe_ckpt"
    train_cfg: dict[str, Any] = {
        "seed": 42,
        "data": {"data_dir": str(data_dir), "tokenizer_name": str(tok_dir)},
        "model": up_payload["model_config"],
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
            "optimizer": "muon_adamw",
            "learning_rate": 3e-4,
            "min_lr": 1e-4,
            "muon_lr": 1e-3,
            "muon_momentum": 0.95,
            "muon_nesterov": True,
            "muon_ns_steps": 5,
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
            "save_interval": 2,
            "save_interval_minutes": 0.0,
            "local_ckpt_staging_dir": str(tmp_path / "staging"),
            "keep_last_checkpoints": 2,
            "init_from": str(upcycled_ckpt),
            "checkpoint_dir": str(ckpt_dir),
            "auto_resume": True,
        },
        "sampling": {"prompts": []},
    }

    res1 = train(train_cfg, tokenizer=tok)
    assert res1["start_step"] == 0
    assert res1["final_step"] == 2
    assert (ckpt_dir / "latest.pt").is_file()

    metrics_records = [
        json.loads(line)
        for line in (ckpt_dir / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    ]
    train_metrics = [rec for rec in metrics_records if rec.get("event") == "train"]
    assert len(train_metrics) >= 2
    assert "moe_load_imbalance" in train_metrics[-1]
    assert "mtp_loss" in train_metrics[-1]

    saved1 = torch.load(ckpt_dir / "latest.pt", map_location="cpu", weights_only=False)
    assert any(
        isinstance(state, dict) and "momentum_buffer" in state
        for state in saved1["optimizer_state_dict"]["state"].values()
    )

    # Resume with auto_resume=True and train to step 4 using restored MuonAdamW states.
    train_cfg["train"]["max_steps"] = 4
    res2 = train(train_cfg, tokenizer=tok)
    assert res2["start_step"] == 2
    assert res2["final_step"] == 4


def test_moe_mtp_eval_ja_sft_generate_and_chat_compatibility(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tok_dir = tmp_path / "ja_tok"
    tok = _build_mini_ja_tokenizer(tok_dir, vocab_size=320)

    dense_ckpt, _ = _save_dense_checkpoint(
        tmp_path / "dense_ckpt",
        vocab_size=len(tok),
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden_dim=64,
        max_seq_len=64,
        tokenizer_name=str(tok_dir),
    )
    moe_ckpt = tmp_path / "moe_ckpt" / "latest.pt"
    upcycle_main(["--input", str(dense_ckpt), "--output", str(moe_ckpt), "--drop-ratio", "0.3"])

    # 1. eval_ja.py evaluates MoE+MTP checkpoint cleanly.
    bpb_file = tmp_path / "bpb.txt"
    bpb_file.write_text("\n\n".join(_JA_CORPUS), encoding="utf-8")
    mock_jcqa = [
        {
            "question": "日本の四季に含まれないものはどれ？",
            "choice0": "春",
            "choice1": "夏",
            "choice2": "秋",
            "choice3": "冬",
            "choice4": "惑星",
            "label": 4,
        }
    ]
    monkeypatch.setattr("src.eval_ja.load_jcommonsenseqa_from_hf", lambda **kwargs: mock_jcqa)

    eval_dir = tmp_path / "eval_out"
    eval_ja_main(
        [
            "--checkpoint",
            str(moe_ckpt),
            "--name",
            "ja_moe_test",
            "--bpb-text-file",
            str(bpb_file),
            "--output-dir",
            str(eval_dir),
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--batch-size",
            "2",
        ]
    )
    eval_json = json.loads((eval_dir / "ja_moe_test.json").read_text(encoding="utf-8"))
    assert eval_json["vocab_size"] == len(tok)
    assert 0.0 < eval_json["bpb"]["bpb"] < 100.0
    assert eval_json["jcommonsenseqa"]["num_samples"] == 1
    assert "ja_moe_test" in format_comparison_table(load_eval_results([eval_dir]))

    # 2. generate.py loader + generation work cleanly on MoE+MTP checkpoint.
    gen_model, _ = load_model_from_checkpoint(moe_ckpt, device=torch.device("cpu"))
    prompt_ids = torch.tensor([tok.encode("日本の四季", add_special_tokens=False)], dtype=torch.long)
    out_tokens = gen_model.generate(prompt_ids, max_new_tokens=5, temperature=0.0)
    assert out_tokens.size(1) == prompt_ids.size(1) + 5

    # 3. sft.py initializes from MoE+MTP checkpoint and chat.py generates reply.
    records = [
        {"instruction": "日本の四季を教えて。", "input": "", "output": "春夏秋冬の四つです。"},
        {"instruction": "東京は何の都市？", "input": "", "output": "日本の首都です。"},
        {"instruction": "AIとは？", "input": "", "output": "人工知能のことです。"},
    ]
    sft_ckpt_dir = tmp_path / "sft_moe_ckpt"
    sft_cfg = {
        "seed": 42,
        "sft": {"init_from": str(moe_ckpt)},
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
            "keep_last_checkpoints": 2,
            "checkpoint_dir": str(sft_ckpt_dir),
            "auto_resume": True,
        },
        "sampling": {"prompts": []},
    }
    sft_summary = sft_train(sft_cfg, records=records, tokenizer=tok)
    assert sft_summary["final_step"] == 1
    assert find_latest_checkpoint(sft_ckpt_dir) is not None

    sft_model, _ = load_model_from_checkpoint(sft_ckpt_dir, device=torch.device("cpu"))
    reply = generate_reply(
        sft_model,
        tokenizer=tok,
        user_message="日本の四季を教えてください。",
        max_new_tokens=6,
        temperature=0.0,
        device=torch.device("cpu"),
    )
    assert isinstance(reply, str)


def test_hf_token_dataset_split_sync_throttled_logs_and_notebooks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. Verify throttled progress logging + 50/25/25 token mixture creation.
    tok_dir = tmp_path / "tok"
    tok = _build_mini_ja_tokenizer(tok_dir, vocab_size=320)
    data_dir = tmp_path / "mixed_data"
    meta = prepare_mixed_tokens(
        sources=[
            MixSource(name="general", ratio=0.50, iter_factory=lambda: iter(_JA_CORPUS * 80)),
            MixSource(name="wikipedia", ratio=0.25, iter_factory=lambda: iter(_JA_CORPUS * 80)),
            MixSource(name="dialogue", ratio=0.25, iter_factory=lambda: iter(_JA_CORPUS * 80)),
        ],
        tokenizer=tok,
        output_dir=data_dir,
        max_tokens=2000,
        val_ratio=0.1,
        seed=42,
        chunk_size=256,
        show_progress=True,
        log_interval_sec=60.0,
    )
    out_log = capsys.readouterr().out
    progress_lines = [line for line in out_log.splitlines() if "[prepare_anneal] progress" in line]
    assert len(progress_lines) <= 2
    assert meta["train_tokens"] + meta["val_tokens"] == 2000
    assert abs(meta["mixture"]["general"]["actual_ratio"] - 0.50) <= 0.08

    # 2. Verify split upload + byte-exact download & reassembly via mocked HF Hub.
    fake_hub: dict[str, bytes] = {}

    class _FakeHfApi:
        def __init__(self, token: str | None = None) -> None:
            self.token = token

        def create_repo(self, **kwargs: Any) -> None:
            return None

        def upload_file(self, **kwargs: Any) -> None:
            fake_hub[kwargs["path_in_repo"]] = Path(kwargs["path_or_fileobj"]).read_bytes()

    cache_dir = tmp_path / "hf_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    def _fake_download(*, repo_id: str, filename: str, repo_type: str, token: str | None = None) -> str:
        del repo_id, repo_type, token
        if filename not in fake_hub:
            raise FileNotFoundError(filename)
        cached = cache_dir / filename.replace("/", "__")
        cached.write_bytes(fake_hub[filename])
        return str(cached)

    monkeypatch.setattr("src.hf_sync.HfApi", _FakeHfApi)
    monkeypatch.setattr("src.hf_sync.hf_hub_download", _fake_download)

    upload_res = upload_token_dataset_to_hf(
        data_dir=data_dir,
        repo_id="yakit/ja-100m-moe-data",
        token="hf_test_dummy",
        split_chunk_bytes=1200,
        tokenizer_dir=tok_dir,
    )
    assert "train.bin.part.000" in upload_res["uploaded_files"]
    assert "train.bin.part.001" in upload_res["uploaded_files"]
    assert "val.bin" in upload_res["uploaded_files"]
    assert "meta.json" in upload_res["uploaded_files"]
    assert "tokenizer/tokenizer.json" in upload_res["uploaded_files"]

    dl_dir = tmp_path / "downloaded_data"
    download_token_dataset_from_hf(
        repo_id="yakit/ja-100m-moe-data",
        local_data_dir=dl_dir,
        token="hf_test_dummy",
    )
    assert (dl_dir / "train.bin").read_bytes() == (data_dir / "train.bin").read_bytes()
    assert (dl_dir / "val.bin").read_bytes() == (data_dir / "val.bin").read_bytes()
    assert json.loads((dl_dir / "meta.json").read_text(encoding="utf-8"))["train_tokens"] == meta["train_tokens"]
    assert (dl_dir / "tokenizer" / "tokenizer.json").is_file()

    # 3. Validate notebooks 04 and 05 structure and key flags.
    nb04 = json.loads((_REPO_ROOT / "notebooks/04_prepare_tokens_hf_cpu.ipynb").read_text(encoding="utf-8"))
    nb05 = json.loads((_REPO_ROOT / "notebooks/05_train_moe_upcycle_universal.ipynb").read_text(encoding="utf-8"))
    assert nb04["nbformat"] == 4
    assert nb05["nbformat"] == 4

    nb04_src = "\n".join("".join(c["source"]) for c in nb04["cells"])
    nb05_src = "\n".join("".join(c["source"]) for c in nb05["cells"])

    assert "--push-hf-dataset" in nb04_src
    assert "--log-interval-sec" in nb04_src
    assert "prepare_anneal_data.py" in nb04_src
    assert "subprocess.Popen" in nb04_src

    assert "src/upcycle.py" in nb05_src
    assert "configs/ja_300m_a100m_moe_upcycle.yaml" in nb05_src
    assert "download_token_dataset_from_hf" in nb05_src
    assert "torchrun" in nb05_src
    assert "--no-abort-on-t4" in nb05_src
    assert "--max-wall-minutes" in nb05_src
    assert "runtime.unassign()" in nb05_src
    assert "PYTHONUNBUFFERED" in nb05_src
    assert "subprocess.Popen" in nb05_src
