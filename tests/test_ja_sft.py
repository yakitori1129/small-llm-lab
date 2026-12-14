from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest
import torch
from transformers import AutoTokenizer

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.chat import generate_reply
from src.chat_format import (
    ASSISTANT_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    IGNORE_INDEX,
    PAD_TOKEN,
    SPECIAL_TOKENS,
    USER_TOKEN,
    build_chat_prompt_ids,
    encode_no_special,
    encode_sft_example,
    get_special_token_ids,
)
from src.config import find_latest_checkpoint, load_yaml_config
from src.generate import load_model_from_checkpoint
from src.model import ModelConfig, SmallLM
from src.prepare_data import prepare_tokens_from_iterator
from src.sft import extract_turns_from_record, make_sft_collate_fn, sft_train
from src.train import _make_grad_scaler, configure_optimizer, resolve_max_steps, save_checkpoint
from src.train_tokenizer import train_bpe_tokenizer

_SAMPLE_JA_CORPUS = [
    "日本の四季には春、夏、秋、冬があり、それぞれに美しい自然の風景があります。",
    "人工知能とは、人間の知能や学習能力をコンピュータで再現しようとする技術です。",
    "東京は日本の首都であり、伝統的な神社仏閣と現代的な高層ビルが共存しています。",
    "事前学習では大量のテキストから次のトークンを予測することで言語構造を学びます。",
    "丁寧な説明と簡潔な回答を心がけることで、使いやすい対話システムを構築できます。",
]


def _build_mini_ja_tokenizer(tok_dir: Path, vocab_size: int = 320):
    train_bpe_tokenizer(
        _SAMPLE_JA_CORPUS * 10,
        output_dir=tok_dir,
        vocab_size=vocab_size,
        min_frequency=1,
        show_progress=False,
    )
    return AutoTokenizer.from_pretrained(str(tok_dir))


def test_train_ja_mini_tokenizer(tmp_path: Path) -> None:
    tok_dir = tmp_path / "ja_tokenizer"
    tok = _build_mini_ja_tokenizer(tok_dir, vocab_size=320)

    assert (tok_dir / "tokenizer.json").is_file()
    assert len(tok) <= 320

    special_ids = get_special_token_ids(tok)
    for tok_str in SPECIAL_TOKENS:
        assert tok_str in tok.get_vocab()
    assert tok.bos_token == BOS_TOKEN
    assert tok.eos_token == EOS_TOKEN
    assert tok.pad_token == PAD_TOKEN
    assert USER_TOKEN in tok.all_special_tokens
    assert ASSISTANT_TOKEN in tok.all_special_tokens
    assert len(set(special_ids.values())) == 5

    for text in ("日本の四季には春がある。", "AI技術\nテスト 123"):
        ids = encode_no_special(tok, text)
        assert len(ids) > 0
        assert tok.decode(ids, skip_special_tokens=False) == text

    # Also verify batched fast-tokenizer path in prepare_tokens_from_iterator.
    data_dir = tmp_path / "ja_data"
    meta = prepare_tokens_from_iterator(
        _SAMPLE_JA_CORPUS * 6,
        tokenizer=tok,
        output_dir=data_dir,
        val_ratio=0.1,
        max_tokens=300,
        seed=42,
        chunk_size=64,
        batch_size=8,
    )
    assert meta["dtype"] == "uint16"
    assert meta["train_tokens"] > 0
    assert meta["val_tokens"] > 0


def test_sft_loss_masking_only_assistant(tmp_path: Path) -> None:
    tok = _build_mini_ja_tokenizer(tmp_path / "tok", vocab_size=320)
    ids = get_special_token_ids(tok)
    user_id = ids["user_id"]
    assistant_id = ids["assistant_id"]
    eos_id = ids["eos_id"]

    user_text = "日本の四季を教えてください。"
    assistant_text = "春・夏・秋・冬の4つです。"
    u_ids = encode_no_special(tok, user_text)
    a_ids = encode_no_special(tok, assistant_text)

    encoded = encode_sft_example(tok, [(user_text, assistant_text)], max_seq_len=256)
    assert encoded is not None
    input_ids, targets = encoded

    expected_inputs = [user_id, *u_ids, eos_id, assistant_id, *a_ids]
    expected_targets = (
        [IGNORE_INDEX] * (len(u_ids) + 2)  # predicts u_ids, eos_id, assistant_id -> all masked
        + a_ids
        + [eos_id]
    )
    assert input_ids == expected_inputs
    assert targets == expected_targets

    # Verify collate_fn pads input_ids with pad_id and targets with IGNORE_INDEX.
    collate = make_sft_collate_fn(pad_token_id=ids["pad_id"], max_seq_len=256)
    short_ex = encode_sft_example(tok, [("質問", "回答")], max_seq_len=256)
    assert short_ex is not None
    bx, by = collate([encoded, short_ex])
    assert bx.shape == by.shape == (2, len(expected_inputs))
    pad_len = len(expected_inputs) - len(short_ex[0])
    assert torch.all(bx[1, -pad_len:] == ids["pad_id"])
    assert torch.all(by[1, -pad_len:] == IGNORE_INDEX)

    # Verify multi-turn keeps only assistant responses unmasked.
    multi = encode_sft_example(
        tok,
        [("最初の質問", "最初の回答"), ("次の質問", "次の回答")],
        max_seq_len=256,
    )
    assert multi is not None
    m_in, m_tgt = multi
    assert len(m_in) == len(m_tgt)
    assert sum(1 for x in m_tgt if x != IGNORE_INDEX) == (
        len(encode_no_special(tok, "最初の回答"))
        + 1
        + len(encode_no_special(tok, "次の回答"))
        + 1
    )

    # Truncating inside the user prompt leaves zero unmasked targets -> returns None.
    assert encode_sft_example(tok, [(user_text, assistant_text)], max_seq_len=3) is None

    # Verify chat prompt builder drops oldest history turns when over budget.
    prompt_ids = build_chat_prompt_ids(
        tok,
        history=[("古い質問" * 5, "古い回答" * 5)],
        user_message="新しい質問",
        max_prompt_tokens=len(encode_no_special(tok, "新しい質問")) + 3,
    )
    assert prompt_ids[0] == user_id
    assert prompt_ids[-2:] == [eos_id, assistant_id]


def test_sft_one_step_and_chat_inference(tmp_path: Path) -> None:
    tok_dir = tmp_path / "tok"
    tok = _build_mini_ja_tokenizer(tok_dir, vocab_size=320)

    # Save a tiny pretrained checkpoint to initialize SFT from.
    pretrain_ckpt_dir = tmp_path / "pretrain_ckpt"
    model_cfg = ModelConfig(
        vocab_size=len(tok),
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden_dim=64,
        max_seq_len=128,
        tie_word_embeddings=True,
    )
    pretrain_model = SmallLM(model_cfg)
    pretrain_opt = configure_optimizer(
        pretrain_model,
        learning_rate=1e-3,
        weight_decay=0.01,
        beta1=0.9,
        beta2=0.95,
        device_type="cpu",
    )
    scaler = _make_grad_scaler(torch.device("cpu"), torch.float32)
    pretrain_ckpt_path = save_checkpoint(
        checkpoint_dir=pretrain_ckpt_dir,
        step=10,
        tokens_seen=1000,
        raw_model=pretrain_model,
        optimizer=pretrain_opt,
        scaler=scaler,
        config={"data": {"tokenizer_name": str(tok_dir)}},
        keep_last=2,
    )
    before_weights = {
        k: v.clone() for k, v in pretrain_model.state_dict().items()
    }

    records = [
        {
            "instruction": "日本の四季について教えてください。",
            "input": "",
            "output": "日本には春・夏・秋・冬の四季があります。",
        },
        {
            "instruction": "人工知能とは何ですか？",
            "input": "小学生向けに一言で説明してください。",
            "output": "コンピュータが人間のように考えたり学んだりする技術です。",
        },
        {
            "instruction": "東京の特徴を教えてください。",
            "input": "",
            "output": "日本の首都で、伝統と最新技術が融合した都市です。",
        },
        {
            "instruction": "次の文章を要約してください。",
            "input": "今日は朝から晴れて暖かい一日でした。",
            "output": "今日は晴れて暖かかったです。",
        },
    ]
    assert extract_turns_from_record(records[1], {}) is not None

    sft_ckpt_dir = tmp_path / "sft_ckpt"
    sft_cfg = {
        "seed": 42,
        "sft": {"init_from": str(pretrain_ckpt_path)},
        "data": {
            "tokenizer_name": str(tok_dir),
            "instruction_field": "instruction",
            "input_field": "input",
            "output_field": "output",
            "val_ratio": 0.25,
            "max_seq_len": 128,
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
            "sample_interval": 1,
            "save_interval": 1,
            "keep_last_checkpoints": 2,
            "checkpoint_dir": str(sft_ckpt_dir),
            "auto_resume": True,
        },
        "sampling": {
            "prompts": ["日本の四季を教えてください。"],
            "max_new_tokens": 8,
            "temperature": 0.0,
            "top_k": 10,
            "top_p": 0.9,
        },
    }

    summary = sft_train(sft_cfg, records=records, tokenizer=tok)
    assert summary["start_step"] == 0
    assert summary["final_step"] == 1
    assert summary["train_examples"] == 3
    assert summary["val_examples"] == 1
    assert math.isfinite(summary["last_loss"])
    assert math.isfinite(summary["val_loss"])
    assert find_latest_checkpoint(sft_ckpt_dir) is not None

    sft_model, sft_ckpt = load_model_from_checkpoint(sft_ckpt_dir, device=torch.device("cpu"))
    assert sft_ckpt["config"]["data"]["tokenizer_name"] == str(tok_dir)
    assert any(
        not torch.equal(sft_model.state_dict()[k], before_weights[k])
        for k in before_weights
    )

    reply = generate_reply(
        sft_model,
        tokenizer=tok,
        user_message="日本の四季について教えてください。",
        history=[("こんにちは", "こんにちは！何かお手伝いできますか？")],
        max_new_tokens=10,
        temperature=0.0,
        device=torch.device("cpu"),
    )
    assert isinstance(reply, str)


def test_ja_100m_configs_and_notebooks() -> None:
    pretrain_cfg = load_yaml_config(_REPO_ROOT / "configs/colab_ja_100m_pretrain.yaml")
    sft_cfg = load_yaml_config(_REPO_ROOT / "configs/colab_ja_100m_sft.yaml")

    with torch.device("meta"):
        model = SmallLM(ModelConfig.from_dict(pretrain_cfg["model"]))
    params = model.num_parameters()
    assert 98_000_000 <= params <= 120_000_000

    assert pretrain_cfg["data"]["dataset"] == "KantaHayashiAI/ClimbMix-Ja"
    assert pretrain_cfg["data"]["max_tokens"] == 2_500_000_000
    assert pretrain_cfg["train"]["target_tokens"] == 2_500_000_000
    assert pretrain_cfg["train"]["auto_resume"] is True
    assert any("日本" in p or "人工知能" in p for p in pretrain_cfg["sampling"]["prompts"])

    tokens_per_step = (
        pretrain_cfg["train"]["micro_batch_size"]
        * pretrain_cfg["train"]["grad_accum_steps"]
        * pretrain_cfg["model"]["max_seq_len"]
    )
    assert resolve_max_steps(pretrain_cfg["train"], tokens_per_step) == math.ceil(
        2_500_000_000 / tokens_per_step
    )
    assert resolve_max_steps({"max_steps": 123, "target_tokens": 2_500_000_000}, tokens_per_step) == 123

    assert sft_cfg["data"]["dataset"] == "kunishou/databricks-dolly-15k-ja"
    assert sft_cfg["train"]["auto_resume"] is True

    cpu_nb = json.loads((_REPO_ROOT / "notebooks/01_prepare_ja_data_cpu.ipynb").read_text(encoding="utf-8"))
    gpu_nb = json.loads((_REPO_ROOT / "notebooks/02_train_ja_100m_gpu.ipynb").read_text(encoding="utf-8"))
    assert cpu_nb["nbformat"] == 4 and gpu_nb["nbformat"] == 4

    cpu_src = "\n".join("".join(c["source"]) for c in cpu_nb["cells"])
    gpu_src = "\n".join("".join(c["source"]) for c in gpu_nb["cells"])
    assert "train_tokenizer.py" in cpu_src
    assert "prepare_data.py" in cpu_src
    assert "runtime.unassign()" in cpu_src
    assert "/content/data/ja_100m" in gpu_src
    assert "try:" in gpu_src and "finally:" in gpu_src
    assert "runtime.unassign()" in gpu_src
    assert "src/sft.py" in gpu_src
