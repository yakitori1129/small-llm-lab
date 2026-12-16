from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.chat_format import encode_no_special
from src.eval_ja import (
    evaluate_bpb,
    evaluate_jcommonsenseqa,
    format_comparison_table,
    load_bpb_texts_from_file,
    load_eval_results,
    main as eval_ja_main,
)
from src.model import ModelConfig, SmallLM
from src.train import _make_grad_scaler, configure_optimizer, save_checkpoint
from src.train_tokenizer import train_bpe_tokenizer

_CORPUS = [
    "日本の四季には春、夏、秋、冬があり、それぞれ美しい景色が楽しめます。",
    "人工知能は大量のデータから言語や画像の特徴を学習する技術です。",
    "東京は伝統的な文化と最先端の都市機能が調和した街です。",
]


def _build_mini_ja_tokenizer(tok_dir: Path, vocab_size: int = 320):
    train_bpe_tokenizer(
        _CORPUS * 10,
        output_dir=tok_dir,
        vocab_size=vocab_size,
        min_frequency=1,
        show_progress=False,
    )
    return AutoTokenizer.from_pretrained(str(tok_dir))


class _ControlledMockLM(nn.Module):
    """Deterministic mock model assigning fixed log-probabilities per target token ID."""

    def __init__(self, vocab_size: int, max_seq_len: int, preferred_probs: dict[int, float]) -> None:
        super().__init__()
        self.config = SimpleNamespace(vocab_size=vocab_size, max_seq_len=max_seq_len)
        probs = torch.full((vocab_size,), 1e-4, dtype=torch.float32)
        for tid, prob in preferred_probs.items():
            probs[tid] = prob
        probs = probs / probs.sum()
        self.register_buffer("fixed_logits", torch.log(probs))

    def forward(self, input_ids: torch.Tensor, targets: torch.Tensor | None = None):
        del targets
        bsz, seq_len = input_ids.shape
        logits = self.fixed_logits.view(1, 1, -1).expand(bsz, seq_len, -1)
        return logits, None


def test_bpb_exact_formula_and_chunking(tmp_path: Path) -> None:
    tok = _build_mini_ja_tokenizer(tmp_path / "tok", vocab_size=320)
    model = SmallLM(
        ModelConfig(
            vocab_size=len(tok),
            d_model=32,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            mlp_hidden_dim=64,
            max_seq_len=24,
        )
    )
    model.eval()

    short_doc = "日本の四季"
    doc_ids = encode_no_special(tok, short_doc)
    assert len(doc_ids) <= model.config.max_seq_len

    # Manual exact NLL calculation
    seq = [tok.eos_token_id, *doc_ids]
    x = torch.tensor([seq[:-1]], dtype=torch.long)
    y = torch.tensor([seq[1:]], dtype=torch.long)
    with torch.inference_mode():
        logits, _ = model(x)
        expected_nll = float(
            F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), reduction="sum").item()
        )

    expected_bytes = len(short_doc.encode("utf-8"))
    expected_tokens = len(doc_ids)
    expected_mean_loss = expected_nll / expected_tokens
    expected_ppl = math.exp(expected_mean_loss)
    expected_bpb = expected_nll / (math.log(2.0) * expected_bytes)

    res_short = evaluate_bpb(
        model,
        tokenizer=tok,
        texts=[short_doc],
        device=torch.device("cpu"),
        batch_size=4,
    )
    assert res_short["num_docs"] == 1
    assert res_short["total_utf8_bytes"] == expected_bytes
    assert res_short["total_tokens"] == expected_tokens
    assert res_short["total_nll_nats"] == pytest.approx(expected_nll, rel=1e-5)
    assert res_short["mean_loss"] == pytest.approx(expected_mean_loss, rel=1e-5)
    assert res_short["perplexity"] == pytest.approx(expected_ppl, rel=1e-5)
    assert res_short["bpb"] == pytest.approx(expected_bpb, rel=1e-6)

    # Long document (> 3 * max_seq_len): verify every token is scored exactly once
    long_doc = "人工知能は大量のデータから言語の特徴を学習します。" * 8
    long_ids = encode_no_special(tok, long_doc)
    assert len(long_ids) > 3 * model.config.max_seq_len

    res_long_half = evaluate_bpb(
        model,
        tokenizer=tok,
        texts=[long_doc],
        device=torch.device("cpu"),
        batch_size=2,
        stride=None,  # defaults to max_seq_len // 2 = 8
    )
    res_long_full = evaluate_bpb(
        model,
        tokenizer=tok,
        texts=[long_doc],
        device=torch.device("cpu"),
        batch_size=2,
        stride=model.config.max_seq_len,
    )
    assert res_long_half["total_tokens"] == len(long_ids)
    assert res_long_full["total_tokens"] == len(long_ids)
    assert res_long_half["total_utf8_bytes"] == len(long_doc.encode("utf-8"))
    assert res_long_half["bpb"] == pytest.approx(
        res_long_half["total_nll_nats"] / (math.log(2.0) * res_long_half["total_utf8_bytes"]),
        rel=1e-6,
    )

    # Verify local .txt and .jsonl loaders
    txt_file = tmp_path / "eval.txt"
    txt_file.write_text("一段落目です。\n\n二段落目です。\n\n三段落目です。", encoding="utf-8")
    assert load_bpb_texts_from_file(txt_file, max_docs=2) == ["一段落目です。", "二段落目です。"]

    jsonl_file = tmp_path / "eval.jsonl"
    jsonl_file.write_text(
        json.dumps({"text": "テスト文A"}, ensure_ascii=False)
        + "\n"
        + json.dumps({"text": "テスト文B"}, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    assert load_bpb_texts_from_file(jsonl_file) == ["テスト文A", "テスト文B"]


def test_jcommonsenseqa_raw_and_norm_scoring(tmp_path: Path) -> None:
    tok = _build_mini_ja_tokenizer(tmp_path / "tok", vocab_size=320)

    # Craft tokens so short choice wins raw total log-prob while longer choice wins byte-normalized score.
    short_choice = "あ"  # 3 UTF-8 bytes
    long_choice = "いいいいいい"  # 18 UTF-8 bytes (same token count or larger, higher per-byte prob)
    bad_choice = "うう"

    short_ids = encode_no_special(tok, short_choice)
    long_ids = encode_no_special(tok, long_choice)
    bad_ids = encode_no_special(tok, bad_choice)

    # Assign higher per-token prob to long_ids tokens than short_ids tokens,
    # while ensuring short_choice has fewer tokens (or lower total NLL) so raw vs norm diverge.
    # Let's check token lengths and explicitly inspect probabilities:
    preferred: dict[int, float] = {}
    for tid in set(short_ids):
        preferred[tid] = 0.08
    for tid in set(long_ids):
        preferred[tid] = 0.25 if tid not in preferred else preferred[tid]
    for tid in set(bad_ids):
        preferred.setdefault(tid, 0.002)

    mock_model = _ControlledMockLM(vocab_size=len(tok), max_seq_len=64, preferred_probs=preferred)
    # Force distinct disjoint token sets if any overlap occurred; if short_choice and long_choice overlap,
    # ASCII characters guarantee zero overlap with Japanese! Let's assert disjointness cleanly.
    if set(short_ids) & set(long_ids):
        short_choice = "a"  # 1 byte, 1 token
        long_choice = "bbbbbb"  # 6 bytes, multiple tokens -> raw may differ, let's control exact bytes/tokens:
        short_ids = encode_no_special(tok, short_choice)
        long_ids = encode_no_special(tok, long_choice)

    # Use explicit disjoint ASCII strings so exact probabilities are analytically verified:
    # short_choice = "AA" (2 bytes, 2 tokens? let's inspect), long_choice = "BBBBBBBB" (8 bytes)
    # Wait: compute actual log-likelihoods to verify both raw and norm formulas directly!
    s_choice = "x"
    l_choice = "yyyyyyyy"
    b1_choice = "zzz"
    b2_choice = "www"
    b3_choice = "qqq"

    s_toks = encode_no_special(tok, s_choice)
    l_toks = encode_no_special(tok, l_choice)
    b_toks = (
        encode_no_special(tok, b1_choice)
        + encode_no_special(tok, b2_choice)
        + encode_no_special(tok, b3_choice)
    )
    assert not (set(s_toks) & set(l_toks))

    probs_map: dict[int, float] = {}
    # s_toks: p_s -> total log prob = len(s_toks) * log(p_s)
    # l_toks: p_l -> total log prob = len(l_toks) * log(p_l)
    # Choose p_s = 0.05 (1 token -> ll_raw ~ -3.0, ll_norm = -3.0/1 = -3.0)
    # Choose p_l = 0.25 (multiple tokens -> say 8 tokens -> ll_raw ~ 8 * -1.38 = -11.1 < -3.0,
    #                    while ll_norm = -11.1 / 8 = -1.38 > -3.0!)
    # Even normalized by total sum Z: ratio between p_l and p_s stays exact!
    for tid in s_toks:
        probs_map[tid] = 0.01
    for tid in l_toks:
        probs_map[tid] = 0.08
    for tid in b_toks:
        probs_map.setdefault(tid, 0.0005)

    mock_model = _ControlledMockLM(vocab_size=len(tok), max_seq_len=64, preferred_probs=probs_map)
    records = [
        {
            "question": "どちらが長いですか？",
            "choice0": s_choice,
            "choice1": l_choice,
            "choice2": b1_choice,
            "choice3": b2_choice,
            "choice4": b3_choice,
            "label": 1,  # long choice wins acc_norm, short choice wins acc_raw
        },
        {
            "question": "プロンプトが長くても選択肢確率だけが使われますか？" * 3,
            "choice0": l_choice,
            "choice1": b1_choice,
            "choice2": b2_choice,
            "choice3": b3_choice,
            "choice4": b1_choice,
            "label": 0,  # long choice wins both raw and norm against bad choices
        },
    ]

    res = evaluate_jcommonsenseqa(
        mock_model,  # type: ignore[arg-type]
        tokenizer=tok,
        records=records,
        device=torch.device("cpu"),
        batch_size=4,
        norm_mode="byte",
    )
    assert res["num_samples"] == 2
    assert res["correct_raw"] == 1
    assert res["correct_norm"] == 2
    assert res["acc_raw"] == pytest.approx(0.5)
    assert res["acc_norm"] == pytest.approx(1.0)
    assert res["random_baseline"] == pytest.approx(0.2)
    assert res["acc_raw_delta_vs_random"] == pytest.approx(0.3)
    assert res["acc_norm_delta_vs_random"] == pytest.approx(0.8)

    # Also test real SmallLM forward path with token normalization and left-truncation
    real_model = SmallLM(
        ModelConfig(
            vocab_size=len(tok),
            d_model=32,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            mlp_hidden_dim=64,
            max_seq_len=24,
        )
    )
    res_real = evaluate_jcommonsenseqa(
        real_model,
        tokenizer=tok,
        records=records,
        device=torch.device("cpu"),
        batch_size=3,
        norm_mode="token",
    )
    assert 0.0 <= res_real["acc_raw"] <= 1.0
    assert 0.0 <= res_real["acc_norm"] <= 1.0
    assert res_real["norm_mode"] == "token"


def test_eval_ja_json_persistence_and_compare_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    tok_dir = tmp_path / "tok"
    tok = _build_mini_ja_tokenizer(tok_dir, vocab_size=320)

    def _save_tiny_ckpt(ckpt_dir: Path, d_model: int, seed: int) -> Path:
        torch.manual_seed(seed)
        m = SmallLM(
            ModelConfig(
                vocab_size=len(tok),
                d_model=d_model,
                n_layers=2,
                n_heads=4,
                n_kv_heads=2,
                mlp_hidden_dim=64,
                max_seq_len=32,
            )
        )
        opt = configure_optimizer(m, 1e-3, 0.01, 0.9, 0.95, device_type="cpu")
        scaler = _make_grad_scaler(torch.device("cpu"), torch.float32)
        return save_checkpoint(
            ckpt_dir,
            step=5,
            tokens_seen=500,
            raw_model=m,
            optimizer=opt,
            scaler=scaler,
            config={"data": {"tokenizer_name": str(tok_dir)}},
            staging_dir=tmp_path / "staging",
        )

    ckpt_base = _save_tiny_ckpt(tmp_path / "ckpt_base", d_model=32, seed=1)
    ckpt_moe = _save_tiny_ckpt(tmp_path / "ckpt_moe", d_model=48, seed=2)

    bpb_file = tmp_path / "bpb_ja.txt"
    bpb_file.write_text("\n\n".join(_CORPUS), encoding="utf-8")

    mock_jcqa = [
        {
            "question": "日本の四季に含まれないものはどれ？",
            "choice0": "春",
            "choice1": "夏",
            "choice2": "秋",
            "choice3": "冬",
            "choice4": "惑星",
            "label": 4,
        },
        {
            "question": "東京は何の都市？",
            "choice0": "首都",
            "choice1": "砂漠",
            "choice2": "深海",
            "choice3": "衛星",
            "choice4": "氷河",
            "label": 0,
        },
    ]
    monkeypatch.setattr("src.eval_ja.load_jcommonsenseqa_from_hf", lambda **kwargs: mock_jcqa)

    eval_dir = tmp_path / "eval_results"
    eval_ja_main(
        [
            "--checkpoint",
            str(ckpt_base),
            str(ckpt_moe),
            "--name",
            "ja_100m_base",
            "ja_100m_moe",
            "--bpb-text-file",
            str(bpb_file),
            "--output-dir",
            str(eval_dir),
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--batch-size",
            "4",
        ]
    )
    out = capsys.readouterr().out
    assert "ja_100m_base" in out
    assert "ja_100m_moe" in out
    assert "BPB" in out
    assert "JCQA norm" in out

    base_json = eval_dir / "ja_100m_base.json"
    moe_json = eval_dir / "ja_100m_moe.json"
    assert base_json.is_file() and moe_json.is_file()

    base_data = json.loads(base_json.read_text(encoding="utf-8"))
    for key in (
        "name",
        "checkpoint",
        "num_parameters",
        "vocab_size",
        "timestamp",
        "bpb",
        "jcommonsenseqa",
    ):
        assert key in base_data
    assert base_data["vocab_size"] == len(tok)
    assert math.isfinite(base_data["bpb"]["bpb"])
    assert math.isfinite(base_data["bpb"]["perplexity"])
    assert base_data["jcommonsenseqa"]["num_samples"] == 2

    loaded = load_eval_results([eval_dir])
    assert len(loaded) == 2
    table = format_comparison_table(loaded)
    assert "ja_100m_base" in table and "ja_100m_moe" in table

    # Also test --compare standalone
    eval_ja_main(["--compare", str(eval_dir)])
    compare_out = capsys.readouterr().out
    assert "Japanese LLM Evaluation Comparison" in compare_out
    assert "ja_100m_base" in compare_out
    assert "ja_100m_moe" in compare_out
