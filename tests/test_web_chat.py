from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest
import torch
from fastapi.testclient import TestClient
from transformers import AutoTokenizer

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.chat_format import build_chat_prompt_ids as real_build_chat_prompt_ids
from src.model import ModelConfig, SmallLM, apply_repetition_penalty
from src.train import _make_grad_scaler, configure_optimizer, save_checkpoint
from src.train_tokenizer import train_bpe_tokenizer
from src.web_chat import (
    ConversationStore,
    ModelManager,
    create_app,
    discover_models,
    parse_args,
    resolve_tokenizer_path,
    resolve_web_device_and_dtype,
)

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


def _save_tiny_ckpt(
    ckpt_dir: Path,
    *,
    vocab_size: int,
    tokenizer_name: str,
    use_moe: bool = False,
    num_mtp_heads: int = 0,
    seed: int = 42,
    step: int = 5,
) -> Path:
    torch.manual_seed(seed)
    cfg = ModelConfig(
        vocab_size=vocab_size,
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden_dim=64,
        max_seq_len=64,
        use_moe=use_moe,
        moe_start_layer=1 if use_moe else 0,
        num_shared_experts=1,
        num_routed_experts=4,
        moe_top_k=2,
        moe_expert_ffn_mult=0.5,
        num_mtp_heads=num_mtp_heads,
    )
    model = SmallLM(cfg)
    opt = configure_optimizer(model, 1e-3, 0.01, 0.9, 0.95, device_type="cpu")
    scaler = _make_grad_scaler(torch.device("cpu"), torch.float32)
    return save_checkpoint(
        checkpoint_dir=ckpt_dir,
        step=step,
        tokens_seen=512,
        raw_model=model,
        optimizer=opt,
        scaler=scaler,
        config={"seed": seed, "data": {"tokenizer_name": tokenizer_name}},
        staging_dir=None,
        save_step_copy=False,
    )


def _parse_sse_events(body_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for raw_frame in body_text.split("\n\n"):
        frame = raw_frame.strip()
        if not frame:
            continue
        event_name = "message"
        data_lines: list[str] = []
        for line in frame.splitlines():
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


def _make_test_env(tmp_path: Path):
    models_dir = tmp_path / "checkpoints"
    tok_dir = models_dir / "ja_dense" / "tokenizer"
    tok = _build_mini_ja_tokenizer(tok_dir, vocab_size=320)

    dense_ckpt = _save_tiny_ckpt(
        models_dir / "ja_dense",
        vocab_size=len(tok),
        # Simulate a Colab-only path that does not exist locally so nearby fallback is exercised.
        tokenizer_name="/content/nonexistent_colab_tokenizer",
        use_moe=False,
        num_mtp_heads=0,
        seed=1,
    )
    moe_ckpt = _save_tiny_ckpt(
        models_dir / "ja_moe",
        vocab_size=len(tok),
        tokenizer_name=str(tok_dir),
        use_moe=True,
        num_mtp_heads=1,
        seed=2,
    )
    history_file = tmp_path / "chat_history" / "conversations.json"
    manager = ModelManager(
        models_dir=models_dir,
        device_str="cpu",
        dtype_str="fp32",
    )
    store = ConversationStore(history_file)
    app = create_app(manager, store)
    client = TestClient(app)
    return {
        "models_dir": models_dir,
        "tok_dir": tok_dir,
        "tok": tok,
        "dense_ckpt": dense_ckpt,
        "moe_ckpt": moe_ckpt,
        "history_file": history_file,
        "manager": manager,
        "store": store,
        "app": app,
        "client": client,
    }


def test_model_discovery_tokenizer_fallback_and_hotswap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _make_test_env(tmp_path)
    client: TestClient = env["client"]

    # Confirm index HTML is served cleanly without external CDNs.
    index_res = client.get("/")
    assert index_res.status_code == 200
    assert "text/html" in index_res.headers["content-type"]
    assert "1問1答モード" in index_res.text
    assert "https://" not in index_res.text
    assert "http://" not in index_res.text

    # Confirm discovery finds both Dense and MoE checkpoints.
    discovered = discover_models(env["models_dir"])
    names = [m["name"] for m in discovered]
    assert "ja_dense/latest.pt" in names
    assert "ja_moe/latest.pt" in names

    # Verify nearby tokenizer fallback for a Colab-style missing path.
    dense_ckpt_obj = torch.load(env["dense_ckpt"], map_location="cpu", weights_only=False)
    resolved_tok = resolve_tokenizer_path(
        env["dense_ckpt"],
        dense_ckpt_obj,
        models_dir=env["models_dir"],
    )
    assert Path(resolved_tok).resolve() == env["tok_dir"].resolve()

    # Spy on torch.cuda.empty_cache during hot-swap.
    empty_cache_calls = 0

    def _fake_empty_cache() -> None:
        nonlocal empty_cache_calls
        empty_cache_calls += 1

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", _fake_empty_cache)

    models_res = client.get("/api/models")
    assert models_res.status_code == 200
    model_list = models_res.json()["models"]
    dense_entry = next(m for m in model_list if m["name"] == "ja_dense/latest.pt")
    moe_entry = next(m for m in model_list if m["name"] == "ja_moe/latest.pt")

    # Select Dense model.
    sel1 = client.post("/api/models/select", json={"model_id": dense_entry["id"]})
    assert sel1.status_code == 200
    info1 = sel1.json()["active_model"]
    assert info1["use_moe"] is False
    assert "(Dense)" in info1["badge"]
    assert empty_cache_calls >= 1

    calls_before_swap = empty_cache_calls
    # Hot-swap to MoE+MTP model.
    sel2 = client.post("/api/models/select", json={"model_id": moe_entry["id"]})
    assert sel2.status_code == 200
    info2 = sel2.json()["active_model"]
    assert info2["use_moe"] is True
    assert info2["num_mtp_heads"] == 1
    assert "(MoE)" in info2["badge"]
    assert "Active" in info2["badge"]
    assert empty_cache_calls > calls_before_swap


def test_conversation_crud_and_persistence(tmp_path: Path) -> None:
    env = _make_test_env(tmp_path)
    client: TestClient = env["client"]

    # Create two conversations.
    c1 = client.post("/api/conversations", json={"title": "テスト会話1"}).json()
    c2 = client.post("/api/conversations", json={}).json()
    assert c1["title"] == "テスト会話1"
    assert c2["title"] == "新しいチャット"

    # List & get.
    listed = client.get("/api/conversations").json()["conversations"]
    assert len(listed) == 2
    fetched = client.get(f"/api/conversations/{c1['id']}").json()
    assert fetched["id"] == c1["id"]

    # Reload from disk to confirm JSON persistence.
    reloaded = ConversationStore(env["history_file"])
    assert len(reloaded.list_conversations()) == 2

    # Delete single.
    del_res = client.delete(f"/api/conversations/{c1['id']}")
    assert del_res.status_code == 200
    assert client.get(f"/api/conversations/{c1['id']}").status_code == 404
    assert len(client.get("/api/conversations").json()["conversations"]) == 1

    # Clear all.
    clear_res = client.delete("/api/conversations")
    assert clear_res.status_code == 200
    assert client.get("/api/conversations").json()["conversations"] == []


def test_sse_streaming_utf8_and_regenerate_for_dense_and_moe(tmp_path: Path) -> None:
    env = _make_test_env(tmp_path)
    client: TestClient = env["client"]
    models = client.get("/api/models").json()["models"]

    for entry in models:
        sel = client.post("/api/models/select", json={"model_id": entry["id"]})
        assert sel.status_code == 200

        with client.stream(
            "POST",
            "/api/chat/stream",
            json={
                "message": "日本の四季について教えてください。",
                "one_shot": True,
                "temperature": 0.8,
                "top_k": 40,
                "top_p": 0.9,
                "max_new_tokens": 12,
                "repetition_penalty": 1.15,
            },
        ) as resp:
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers["content-type"]
            events = _parse_sse_events("".join(resp.iter_text()))

        ev_names = [name for name, _ in events]
        assert ev_names[0] == "start"
        assert ev_names[-1] == "done"

        start_data = events[0][1]
        done_data = events[-1][1]
        streamed_text = "".join(data["text"] for name, data in events if name == "token")
        assert "\ufffd" not in streamed_text
        assert "\ufffd" not in done_data["content"]
        assert done_data["tokens"] <= 12
        assert done_data["elapsed_sec"] > 0.0
        assert done_data["tokens_per_sec"] >= 0.0
        assert done_data["title"].startswith("日本の四季")

        conv_id = start_data["conversation_id"]
        conv = client.get(f"/api/conversations/{conv_id}").json()
        assert len(conv["messages"]) == 2
        assert conv["messages"][0]["role"] == "user"
        assert conv["messages"][1]["role"] == "assistant"

        # Test regenerate replaces trailing assistant message without duplicating user prompt.
        with client.stream(
            "POST",
            "/api/chat/stream",
            json={
                "conversation_id": conv_id,
                "regenerate": True,
                "one_shot": True,
                "temperature": 0.0,
                "max_new_tokens": 8,
                "repetition_penalty": 1.1,
            },
        ) as resp2:
            assert resp2.status_code == 200
            events2 = _parse_sse_events("".join(resp2.iter_text()))
        assert events2[-1][0] == "done"
        conv_after = client.get(f"/api/conversations/{conv_id}").json()
        assert len(conv_after["messages"]) == 2


def test_one_shot_mode_resets_history_passed_to_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _make_test_env(tmp_path)
    client: TestClient = env["client"]
    models = client.get("/api/models").json()["models"]
    client.post("/api/models/select", json={"model_id": models[0]["id"]})

    recorded_histories: list[list[tuple[str, str]]] = []

    def _spy_build_prompt(tokenizer, history, user_message, max_prompt_tokens=None):
        recorded_histories.append(list(history))
        return real_build_chat_prompt_ids(
            tokenizer,
            history=history,
            user_message=user_message,
            max_prompt_tokens=max_prompt_tokens,
        )

    monkeypatch.setattr("src.web_chat.build_chat_prompt_ids", _spy_build_prompt)

    # Turn 1
    with client.stream(
        "POST",
        "/api/chat/stream",
        json={"message": "最初の質問です", "one_shot": False, "max_new_tokens": 4},
    ) as r1:
        ev1 = _parse_sse_events("".join(r1.iter_text()))
    conv_id = ev1[0][1]["conversation_id"]
    assert ev1[-1][1]["history_turns_used"] == 0
    assert recorded_histories[-1] == []

    # Turn 2 with one_shot=False -> history contains Turn 1
    with client.stream(
        "POST",
        "/api/chat/stream",
        json={
            "conversation_id": conv_id,
            "message": "続きの質問です",
            "one_shot": False,
            "max_new_tokens": 4,
        },
    ) as r2:
        ev2 = _parse_sse_events("".join(r2.iter_text()))
    assert ev2[-1][1]["history_turns_used"] == 1
    assert len(recorded_histories[-1]) == 1
    assert recorded_histories[-1][0][0] == "最初の質問です"

    # Turn 3 with one_shot=True -> model receives EMPTY history even though thread has 2 turns
    with client.stream(
        "POST",
        "/api/chat/stream",
        json={
            "conversation_id": conv_id,
            "message": "リセット質問です",
            "one_shot": True,
            "max_new_tokens": 4,
        },
    ) as r3:
        ev3 = _parse_sse_events("".join(r3.iter_text()))
    assert ev3[-1][1]["history_turns_used"] == 0
    assert recorded_histories[-1] == []


def test_repetition_penalty_math_and_greedy_generation() -> None:
    logits = torch.tensor([[10.0, 6.0, -2.0, 0.0]])
    ctx = torch.tensor([[0, 0, 2]])  # Duplicate token 0 must be penalized only once.

    penalized = apply_repetition_penalty(logits, ctx, repetition_penalty=2.0)
    assert penalized[0, 0].item() == pytest.approx(5.0)
    assert penalized[0, 1].item() == pytest.approx(6.0)
    assert penalized[0, 2].item() == pytest.approx(-4.0)
    assert penalized[0, 3].item() == pytest.approx(0.0)
    # Input tensor must not be mutated.
    assert logits[0, 0].item() == pytest.approx(10.0)

    with pytest.raises(ValueError):
        apply_repetition_penalty(logits, ctx, repetition_penalty=0.0)

    # Constant-logit dummy model verifies greedy generate() avoids repeating seen tokens.
    class _FixedLogitsModel(SmallLM):
        def forward(self, input_ids: torch.Tensor, targets: torch.Tensor | None = None):
            bsz, seqlen = input_ids.shape
            out = torch.full((bsz, seqlen, self.config.vocab_size), 1.0)
            out[:, :, 3] = 10.0
            out[:, :, 4] = 8.0
            out[:, :, 5] = 6.0
            return out, None

    cfg = ModelConfig(
        vocab_size=16,
        d_model=8,
        n_layers=1,
        n_heads=2,
        n_kv_heads=2,
        mlp_hidden_dim=16,
        max_seq_len=16,
    )
    model = _FixedLogitsModel(cfg)
    prompt = torch.tensor([[1, 2]], dtype=torch.long)

    out_no_pen = model.generate(prompt, max_new_tokens=3, temperature=0.0, repetition_penalty=1.0)
    assert out_no_pen[0, 2:].tolist() == [3, 3, 3]

    out_pen = model.generate(prompt, max_new_tokens=3, temperature=0.0, repetition_penalty=2.0)
    # Step 1: 3 (10) -> Step 2: 3 penalized to 5 < 4 (8) -> Step 3: 4 penalized to 4 < 5 (6)
    assert out_pen[0, 2:].tolist() == [3, 4, 5]


def test_stop_endpoint_aborts_active_generation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _make_test_env(tmp_path)
    client: TestClient = env["client"]
    models = client.get("/api/models").json()["models"]
    client.post("/api/models/select", json={"model_id": models[0]["id"]})

    first_token_seen = threading.Event()
    req_id = "stop-test-001"

    def _slow_stream(*args: Any, stop_event: threading.Event | None = None, **kwargs: Any):
        del args, kwargs
        yield {"type": "token", "text": "あ"}
        first_token_seen.set()
        stopped = False
        for _ in range(50):
            if stop_event is not None and stop_event.is_set():
                stopped = True
                break
            time.sleep(0.02)
        yield {
            "type": "done",
            "content": "あ",
            "raw_content": "あ",
            "tokens": 1,
            "elapsed_sec": 0.1,
            "tokens_per_sec": 10.0,
            "stopped": stopped,
        }

    monkeypatch.setattr("src.web_chat.stream_reply_tokens", _slow_stream)

    def _trigger_stop() -> None:
        first_token_seen.wait(timeout=3.0)
        res = client.post("/api/chat/stop", json={"request_id": req_id})
        assert res.status_code == 200
        assert res.json()["stopped"] is True

    stopper = threading.Thread(target=_trigger_stop, daemon=True)
    stopper.start()
    with client.stream(
        "POST",
        "/api/chat/stream",
        json={"message": "テスト", "request_id": req_id, "one_shot": True},
    ) as resp:
        events = _parse_sse_events("".join(resp.iter_text()))
    stopper.join(timeout=3.0)

    assert events[-1][0] == "done"
    assert events[-1][1]["stopped"] is True


def test_cli_defaults_dtype_auto_and_windows_launcher() -> None:
    args = parse_args([])
    assert args.host == "127.0.0.1"
    assert args.port == 7860
    assert args.models_dir == "checkpoints"
    assert args.dtype == "auto"
    assert args.open_browser is False

    args_open = parse_args(["--open-browser", "--dtype", "fp16", "--port", "9000"])
    assert args_open.open_browser is True
    assert args_open.dtype == "fp16"
    assert args_open.port == 9000

    dev, amp_dtype, use_amp, label = resolve_web_device_and_dtype("cpu", "auto")
    assert dev.type == "cpu"
    assert amp_dtype == torch.float32
    assert use_amp is False
    assert label == "fp32"

    bat_path = _REPO_ROOT / "start_chat_gui.bat"
    assert bat_path.is_file()
    bat_text = bat_path.read_text(encoding="utf-8")
    assert r".venv\Scripts\python.exe" in bat_text
    assert r"src\web_chat.py --open-browser" in bat_text
    assert "pause" in bat_text


def test_stream_buffers_split_multibyte_utf8() -> None:
    from src.web_chat import stream_reply_tokens

    class _ByteTokenizer:
        eos_token_id = 0

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            return [b + 1 for b in text.encode("utf-8")]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            raw = bytes(i - 1 for i in ids if not (skip_special_tokens and i == 0) and 1 <= i <= 256)
            return raw.decode("utf-8", errors="replace")

    seq = list("あ".encode("utf-8")) + list("い".encode("utf-8"))  # 6 UTF-8 byte tokens

    class _SeqModel(SmallLM):
        def __init__(self, cfg: ModelConfig, tokens: list[int]) -> None:
            super().__init__(cfg)
            self._tokens = tokens
            self._step = 0

        def forward(self, input_ids: torch.Tensor, targets: torch.Tensor | None = None):
            bsz, seqlen = input_ids.shape
            out = torch.full((bsz, seqlen, self.config.vocab_size), -10.0)
            target_tok = self._tokens[self._step] + 1 if self._step < len(self._tokens) else 0
            out[:, -1, target_tok] = 10.0
            self._step += 1
            return out, None

    cfg = ModelConfig(
        vocab_size=260,
        d_model=8,
        n_layers=1,
        n_heads=2,
        n_kv_heads=2,
        mlp_hidden_dim=16,
        max_seq_len=32,
    )
    model = _SeqModel(cfg, seq)
    chunks = list(
        stream_reply_tokens(
            model,
            _ByteTokenizer(),
            "test",
            history=[],
            max_new_tokens=10,
            temperature=0.0,
            repetition_penalty=1.0,
            device=torch.device("cpu"),
        )
    )
    token_events = [c["text"] for c in chunks if c["type"] == "token" and c["text"]]
    assert token_events == ["あ", "い"]
    assert all("\ufffd" not in t for t in token_events)
    assert chunks[-1]["type"] == "done"
    assert chunks[-1]["content"] == "あい"
    assert chunks[-1]["tokens"] == 6
    assert len(chunks[-1]["token_probs"]) == 6


def test_token_prob_events_top5_byte_labels_and_history_persistence(tmp_path: Path) -> None:
    from src.web_chat import format_token_label

    env = _make_test_env(tmp_path)
    client: TestClient = env["client"]
    tok = env["tok"]

    # Verify byte-safe formatting for a split UTF-8 piece in ByteLevel BPE.
    byte_piece_found = False
    for tid in range(len(tok)):
        decoded = tok.decode([tid], skip_special_tokens=False)
        if "\ufffd" in decoded:
            label = format_token_label(tok, tid)
            assert label.startswith("<byte: 0x") and label.endswith(">")
            assert "\ufffd" not in label
            byte_piece_found = True
            break
    assert byte_piece_found

    models = client.get("/api/models").json()["models"]
    dense_entry = next(m for m in models if m["name"] == "ja_dense/latest.pt")
    client.post("/api/models/select", json={"model_id": dense_entry["id"]})

    with client.stream(
        "POST",
        "/api/chat/stream",
        json={
            "message": "日本の四季",
            "one_shot": True,
            "temperature": 0.9,
            "max_new_tokens": 6,
            "seed": 7,
        },
    ) as resp:
        assert resp.status_code == 200
        events = _parse_sse_events("".join(resp.iter_text()))

    tok_infos = [d["token_info"] for n, d in events if n == "token" and "token_info" in d]
    done_data = events[-1][1]
    assert len(tok_infos) == done_data["tokens"]
    assert len(tok_infos) > 0
    for ti in tok_infos:
        assert "token_id" in ti and "token_str" in ti and "prob" in ti
        assert 0.0 <= ti["prob"] <= 1.0
        assert 1 <= len(ti["top5"]) <= 5
        assert sum(c["prob"] for c in ti["top5"]) <= 1.0001
        assert "\ufffd" not in ti["token_str"]

    # Confirm token_probs are persisted in conversations.json.
    reloaded = ConversationStore(env["history_file"])
    conv = reloaded.get_conversation(done_data["conversation_id"])
    assert conv is not None
    asst_msg = conv["messages"][-1]
    assert asst_msg["role"] == "assistant"
    assert len(asst_msg["token_probs"]) == done_data["tokens"]
    assert asst_msg["seed"] == 7


def test_what_if_branch_regeneration(tmp_path: Path) -> None:
    env = _make_test_env(tmp_path)
    client: TestClient = env["client"]
    models = client.get("/api/models").json()["models"]
    dense_entry = next(m for m in models if m["name"] == "ja_dense/latest.pt")
    client.post("/api/models/select", json={"model_id": dense_entry["id"]})

    with client.stream(
        "POST",
        "/api/chat/stream",
        json={
            "message": "人工知能とは何ですか？",
            "one_shot": True,
            "temperature": 0.0,
            "max_new_tokens": 6,
            "repetition_penalty": 1.0,
        },
    ) as r1:
        ev1 = _parse_sse_events("".join(r1.iter_text()))

    done1 = ev1[-1][1]
    conv_id = done1["conversation_id"]
    msg_id = done1["message_id"]
    orig_probs = done1["token_probs"]
    assert len(orig_probs) >= 3

    branch_idx = 1
    orig_tid = orig_probs[branch_idx]["token_id"]
    alt_candidates = [c for c in orig_probs[branch_idx]["top5"] if c["token_id"] != orig_tid]
    assert len(alt_candidates) >= 1
    alt_tid = alt_candidates[0]["token_id"]

    with client.stream(
        "POST",
        "/api/chat/branch",
        json={
            "conversation_id": conv_id,
            "message_id": msg_id,
            "token_index": branch_idx,
            "new_token_id": alt_tid,
            "temperature": 0.0,
            "max_new_tokens": 6,
            "repetition_penalty": 1.0,
        },
    ) as r2:
        assert r2.status_code == 200
        ev2 = _parse_sse_events("".join(r2.iter_text()))

    assert ev2[0][0] == "start"
    assert ev2[-1][0] == "done"
    done2 = ev2[-1][1]
    new_probs = done2["token_probs"]
    assert new_probs[0]["token_id"] == orig_probs[0]["token_id"]
    assert new_probs[branch_idx]["token_id"] == alt_tid
    assert new_probs[branch_idx].get("branched") is True

    conv = client.get(f"/api/conversations/{conv_id}").json()
    assert len(conv["messages"]) == 2
    assert conv["messages"][1]["token_probs"][branch_idx]["token_id"] == alt_tid


def test_moe_brain_scan_stats_present_for_moe_and_omitted_for_dense(tmp_path: Path) -> None:
    from src.chat_format import build_chat_prompt_ids
    from src.web_chat import stream_reply_tokens

    env = _make_test_env(tmp_path)
    client: TestClient = env["client"]
    models = client.get("/api/models").json()["models"]
    dense_entry = next(m for m in models if m["name"] == "ja_dense/latest.pt")
    moe_entry = next(m for m in models if m["name"] == "ja_moe/latest.pt")

    # 1. Dense model omits moe_stats and per-token moe_experts.
    client.post("/api/models/select", json={"model_id": dense_entry["id"]})
    with client.stream(
        "POST",
        "/api/chat/stream",
        json={"message": "テスト", "one_shot": True, "max_new_tokens": 5, "temperature": 0.0},
    ) as r_dense:
        ev_dense = _parse_sse_events("".join(r_dense.iter_text()))
    assert ev_dense[-1][1]["moe_stats"] is None
    assert all("moe_experts" not in tp for tp in ev_dense[-1][1]["token_probs"])

    # 2. MoE model returns moe_stats and per-token moe_experts without altering greedy output.
    client.post("/api/models/select", json={"model_id": moe_entry["id"]})
    moe_model, moe_tok, _ = env["manager"].get_snapshot()
    prompt_ids = build_chat_prompt_ids(moe_tok, history=[], user_message="テスト")
    ref_out = moe_model.generate(
        torch.tensor([prompt_ids], dtype=torch.long),
        max_new_tokens=5,
        temperature=0.0,
        repetition_penalty=1.0,
        eos_token_id=moe_tok.eos_token_id,
    )[0, len(prompt_ids) :].tolist()

    chunks = list(
        stream_reply_tokens(
            moe_model,
            moe_tok,
            "テスト",
            history=[],
            max_new_tokens=5,
            temperature=0.0,
            repetition_penalty=1.0,
            device=torch.device("cpu"),
        )
    )
    done_moe = chunks[-1]
    moe_stats = done_moe["moe_stats"]
    assert moe_stats is not None
    assert moe_stats["num_experts"] == 4
    assert moe_stats["top_k"] == 2
    assert moe_stats["total_tokens"] == done_moe["tokens"]
    assert len(moe_stats["layers"]) == 1  # moe_start_layer=1 in 2-layer model
    for layer_info in moe_stats["layers"]:
        assert sum(layer_info["counts"]) == moe_stats["total_tokens"] * moe_stats["top_k"]
        assert len(layer_info["avg_weights"]) == 4

    gen_ids = [tp["token_id"] for tp in done_moe["token_probs"]]
    for g_id, r_id in zip(gen_ids, ref_out):
        assert g_id == r_id
    if done_moe["tokens"] > 0:
        assert "moe_experts" in done_moe["token_probs"][0]
        assert len(done_moe["token_probs"][0]["moe_experts"]["top_experts"]) >= 1


def test_completion_base_mode_no_chat_special_tokens(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _make_test_env(tmp_path)
    client: TestClient = env["client"]
    models = client.get("/api/models").json()["models"]
    moe_entry = next(m for m in models if m["name"] == "ja_moe/latest.pt")
    client.post("/api/models/select", json={"model_id": moe_entry["id"]})

    chat_builder_called = False

    def _forbid_chat_builder(*args: Any, **kwargs: Any):
        nonlocal chat_builder_called
        chat_builder_called = True
        return real_build_chat_prompt_ids(*args, **kwargs)

    monkeypatch.setattr("src.web_chat.build_chat_prompt_ids", _forbid_chat_builder)

    with client.stream(
        "POST",
        "/api/chat/stream",
        json={
            "message": "日本の四季には",
            "mode": "completion",
            "max_new_tokens": 6,
            "temperature": 0.0,
        },
    ) as resp:
        assert resp.status_code == 200
        events = _parse_sse_events("".join(resp.iter_text()))

    assert chat_builder_called is False
    assert events[0][1]["mode"] == "completion"
    assert events[-1][1]["mode"] == "completion"
    assert events[-1][1]["moe_stats"] is not None


def test_arena_comparison_concurrent_and_oom_sequential_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _make_test_env(tmp_path)
    client: TestClient = env["client"]
    models = client.get("/api/models").json()["models"]
    dense_entry = next(m for m in models if m["name"] == "ja_dense/latest.pt")
    moe_entry = next(m for m in models if m["name"] == "ja_moe/latest.pt")

    # 1. Normal concurrent execution comparing Dense (left) vs MoE (right).
    with client.stream(
        "POST",
        "/api/arena/stream",
        json={
            "left_model_id": dense_entry["id"],
            "right_model_id": moe_entry["id"],
            "message": "日本の首都はどこですか？",
            "mode": "chat",
            "one_shot": True,
            "max_new_tokens": 5,
            "temperature": 0.5,
            "seed": 42,
        },
    ) as resp:
        assert resp.status_code == 200
        events = _parse_sse_events("".join(resp.iter_text()))

    assert events[0][0] == "arena_start"
    assert events[0][1]["execution_mode"] == "concurrent"
    side_dones = {d["side"]: d for n, d in events if n == "side_done"}
    assert set(side_dones.keys()) == {"left", "right"}
    assert side_dones["left"]["moe_stats"] is None
    assert side_dones["right"]["moe_stats"] is not None
    assert events[-1][0] == "arena_done"

    # 2. Simulated CUDA OOM triggers automatic sequential fallback and still succeeds.
    env["manager"].unload_model()
    orig_load_bundle = env["manager"]._load_bundle
    load_count = 0

    def _oom_on_second_concurrent_load(*args: Any, **kwargs: Any):
        nonlocal load_count
        load_count += 1
        if load_count == 2:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return orig_load_bundle(*args, **kwargs)

    monkeypatch.setattr(env["manager"], "_load_bundle", _oom_on_second_concurrent_load)

    with client.stream(
        "POST",
        "/api/arena/stream",
        json={
            "left_model_id": dense_entry["id"],
            "right_model_id": moe_entry["id"],
            "message": "昔々あるところに、",
            "mode": "completion",
            "max_new_tokens": 4,
            "temperature": 0.0,
        },
    ) as resp2:
        assert resp2.status_code == 200
        events2 = _parse_sse_events("".join(resp2.iter_text()))

    assert events2[0][1]["execution_mode"] == "sequential"
    side_dones2 = {d["side"]: d for n, d in events2 if n == "side_done"}
    assert set(side_dones2.keys()) == {"left", "right"}
    assert events2[-1][0] == "arena_done"
    assert events2[-1][1]["execution_mode"] == "sequential"


def test_seed_pinning_reproducibility(tmp_path: Path) -> None:
    env = _make_test_env(tmp_path)
    client: TestClient = env["client"]
    models = client.get("/api/models").json()["models"]
    dense_entry = next(m for m in models if m["name"] == "ja_dense/latest.pt")
    client.post("/api/models/select", json={"model_id": dense_entry["id"]})

    def _run_with_seed(seed_val: int) -> list[int]:
        with client.stream(
            "POST",
            "/api/chat/stream",
            json={
                "message": "人工知能とは、",
                "mode": "completion",
                "temperature": 1.0,
                "top_k": 50,
                "top_p": 0.95,
                "max_new_tokens": 10,
                "seed": seed_val,
            },
        ) as resp:
            assert resp.status_code == 200
            evs = _parse_sse_events("".join(resp.iter_text()))
        return [tp["token_id"] for tp in evs[-1][1]["token_probs"]]

    run_a = _run_with_seed(1234)
    run_b = _run_with_seed(1234)
    run_c = _run_with_seed(9876)
    assert run_a == run_b
    assert len(run_a) > 0
    assert run_a != run_c

