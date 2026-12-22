from __future__ import annotations

import argparse
import asyncio
import datetime
import gc
import hashlib
import json
import os
import re
import sys
import threading
import time
import uuid
import webbrowser
from collections.abc import AsyncIterator, Callable, Iterator
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.chat_format import (
    build_chat_prompt_ids,
    encode_no_special,
    get_special_token_ids,
)
from src.config import find_latest_checkpoint
from src.generate import load_model_from_checkpoint
from src.model import SmallLM, sample_next_token
from src.train import resolve_device_and_dtype, set_seed

_STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")

DEFAULT_GEN_PARAMS: dict[str, Any] = {
    "temperature": 0.7,
    "top_k": 40,
    "top_p": 0.9,
    "max_new_tokens": 256,
    "repetition_penalty": 1.1,
}


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _format_params_m(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1e6:.1f}M"
    if n >= 1_000:
        return f"{n / 1e3:.1f}K"
    return str(n)


def resolve_web_device_and_dtype(
    device_str: str = "auto",
    dtype_str: str = "auto",
) -> tuple[torch.device, torch.dtype, bool, str]:
    """Resolve device and AMP dtype, supporting dtype='auto' safely."""
    norm_dtype = (dtype_str or "auto").strip().lower()
    if norm_dtype == "auto":
        if device_str == "cpu":
            chosen = "fp32"
        elif device_str == "auto":
            if torch.cuda.is_available():
                chosen = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
            else:
                chosen = "fp32"
        else:
            target = torch.device(device_str)
            if target.type == "cuda":
                chosen = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
            else:
                chosen = "fp32"
    else:
        chosen = norm_dtype

    device, amp_dtype, use_amp = resolve_device_and_dtype(device_str, chosen)
    if amp_dtype == torch.bfloat16:
        dtype_label = "bf16"
    elif amp_dtype == torch.float16:
        dtype_label = "fp16"
    else:
        dtype_label = "fp32"
    return device, amp_dtype, use_amp, dtype_label


def _make_model_id(path: Path) -> str:
    norm = os.path.normcase(str(path.resolve()))
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()[:12]


def _make_display_name(path: Path, base_dir: Path | None) -> str:
    if base_dir is not None:
        try:
            rel = path.resolve().relative_to(base_dir.resolve())
            return rel.as_posix()
        except ValueError:
            pass
    if path.parent.name and path.name in ("latest.pt", "prev.pt"):
        return f"{path.parent.name}/{path.name}"
    return path.name


def discover_models(
    models_dir: str | Path = "checkpoints",
    explicit_checkpoint: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Discover checkpoint .pt files under models_dir without loading weights into RAM."""
    base_dir = Path(models_dir)
    entries: list[dict[str, Any]] = []
    seen_resolved: set[Path] = set()

    def _add_file(path: Path, is_explicit: bool = False) -> None:
        resolved = path.resolve()
        if resolved in seen_resolved or not resolved.is_file():
            return
        seen_resolved.add(resolved)
        stat = resolved.stat()
        entries.append(
            {
                "id": _make_model_id(resolved),
                "name": _make_display_name(resolved, base_dir if base_dir.exists() else None),
                "path": str(resolved),
                "size_mb": round(stat.st_size / (1024 * 1024), 1),
                "mtime": stat.st_mtime,
                "explicit": is_explicit,
            }
        )

    if explicit_checkpoint is not None:
        explicit_resolved = find_latest_checkpoint(explicit_checkpoint)
        if explicit_resolved is not None:
            _add_file(explicit_resolved, is_explicit=True)

    if base_dir.is_dir():
        found: list[Path] = []
        by_parent: dict[Path, list[Path]] = {}
        for pt_path in base_dir.rglob("*.pt"):
            if not pt_path.is_file():
                continue
            if pt_path.name.startswith("."):
                continue
            by_parent.setdefault(pt_path.parent.resolve(), []).append(pt_path)

        for parent, files in sorted(by_parent.items(), key=lambda kv: str(kv[0])):
            non_prev = [p for p in files if p.name != "prev.pt"]
            candidates = non_prev if non_prev else files
            candidates.sort(
                key=lambda p: (
                    0 if p.name == "latest.pt" else 1,
                    -p.stat().st_mtime,
                    p.name,
                )
            )
            found.extend(candidates)

        for pt_path in found:
            _add_file(pt_path, is_explicit=False)

    return entries


def _is_tokenizer_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    return any(
        (path / name).is_file()
        for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "tokenizer.model")
    )


def _looks_like_local_path(value: str) -> bool:
    return (
        value.startswith("/")
        or value.startswith("\\")
        or value.startswith("~")
        or value.startswith("./")
        or value.startswith("../")
        or value.startswith(".\\")
        or value.startswith("..\\")
        or bool(_WIN_DRIVE_RE.match(value))
    )


def resolve_tokenizer_path(
    ckpt_path: Path,
    ckpt: dict[str, Any],
    explicit_tokenizer: str | None = None,
    models_dir: Path | None = None,
) -> str:
    """Resolve tokenizer directory or HF ID with nearby local fallbacks."""
    if explicit_tokenizer:
        return str(explicit_tokenizer)

    ckpt_tok = ckpt.get("config", {}).get("data", {}).get("tokenizer_name")
    if isinstance(ckpt_tok, str) and ckpt_tok.strip():
        candidate = Path(ckpt_tok).expanduser()
        if candidate.exists():
            return str(candidate.resolve())

    fallback_dirs: list[Path] = [
        ckpt_path.parent / "tokenizer",
        ckpt_path.parent,
        ckpt_path.parent.parent / "tokenizer",
        ckpt_path.parent.parent / "tokenizer_ja_32k",
    ]
    if models_dir is not None:
        fallback_dirs.extend(
            [
                models_dir / "tokenizer",
                models_dir / "tokenizer_ja_32k",
            ]
        )
    fallback_dirs.extend(
        [
            _REPO_ROOT / "tokenizer",
            _REPO_ROOT / "tokenizer_ja_32k",
            _REPO_ROOT / "artifacts" / "tokenizer_ja_32k",
            _REPO_ROOT / "artifacts" / "tokenizer",
        ]
    )

    seen: set[Path] = set()
    for d in fallback_dirs:
        try:
            rd = d.resolve()
        except OSError:
            continue
        if rd in seen:
            continue
        seen.add(rd)
        if _is_tokenizer_dir(rd):
            return str(rd)

    if isinstance(ckpt_tok, str) and ckpt_tok.strip() and not _looks_like_local_path(ckpt_tok.strip()):
        return ckpt_tok.strip()

    raise FileNotFoundError(
        f"トークナイザーが見つかりませんでした (checkpoint={ckpt_path}, "
        f"config.data.tokenizer_name={ckpt_tok!r})。"
        "--tokenizer を明示指定するか、チェックポイント近くに tokenizer/ を配置してください。"
    )


def _default_tokenizer_loader(name_or_path: str) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(name_or_path))


def _build_model_badge(
    num_params: int,
    active_params: int,
    use_moe: bool,
    device: torch.device,
    dtype_label: str,
) -> str:
    dev_label = device.type.upper()
    if use_moe:
        return (
            f"{_format_params_m(num_params)} / Active {_format_params_m(active_params)} "
            f"(MoE) · {dev_label} · {dtype_label}"
        )
    return f"{_format_params_m(num_params)} (Dense) · {dev_label} · {dtype_label}"


def _prepare_prompt_and_stop_ids(
    tokenizer: Any,
    history: list[tuple[str, str]],
    user_message: str,
    max_seq_len: int,
) -> tuple[list[int], set[int]]:
    """Build chat prompt IDs using special chat tokens, falling back for plain tokenizers."""
    max_prompt_tokens = max(3, max_seq_len - 1)
    try:
        special_ids = get_special_token_ids(tokenizer)
        prompt_ids = build_chat_prompt_ids(
            tokenizer,
            history=history,
            user_message=user_message,
            max_prompt_tokens=max_prompt_tokens,
        )
        stop_ids = {int(special_ids["eos_id"]), int(special_ids["user_id"])}
        return prompt_ids, stop_ids
    except ValueError:
        segments: list[str] = []
        for past_user, past_assistant in history:
            segments.append(f"User: {past_user}\nAssistant: {past_assistant}\n")
        cur_prompt = f"User: {user_message}\nAssistant: "
        while segments and len(encode_no_special(tokenizer, "".join(segments) + cur_prompt)) > max_prompt_tokens:
            segments.pop(0)
        prompt_ids = encode_no_special(tokenizer, "".join(segments) + cur_prompt)
        if len(prompt_ids) > max_prompt_tokens:
            prompt_ids = prompt_ids[-max_prompt_tokens:]
        if not prompt_ids:
            eos_fallback = getattr(tokenizer, "eos_token_id", None)
            prompt_ids = [int(eos_fallback) if eos_fallback is not None else 0]
        stop_ids: set[int] = set()
        tok_eos = getattr(tokenizer, "eos_token_id", None)
        if tok_eos is not None:
            stop_ids.add(int(tok_eos))
        return prompt_ids, stop_ids


@torch.no_grad()
def stream_reply_tokens(
    model: SmallLM,
    tokenizer: Any,
    user_message: str,
    *,
    history: list[tuple[str, str]] | None = None,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_k: int | None = 40,
    top_p: float | None = 0.9,
    repetition_penalty: float = 1.1,
    device: torch.device | None = None,
    amp_dtype: torch.dtype = torch.float32,
    use_amp: bool = False,
    stop_event: threading.Event | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield incremental UTF-8-safe token deltas and a final stats dict."""
    target_device = device or next(model.parameters()).device
    effective_history = history or []
    prompt_ids, stop_ids = _prepare_prompt_and_stop_ids(
        tokenizer,
        history=effective_history,
        user_message=user_message,
        max_seq_len=model.config.max_seq_len,
    )

    top_k_val = int(top_k) if top_k is not None and int(top_k) > 0 else None
    top_p_val = float(top_p) if top_p is not None and 0.0 < float(top_p) < 1.0 else None
    rep_penalty = float(repetition_penalty)
    max_tokens = max(1, int(max_new_tokens))

    idx = torch.tensor([prompt_ids], dtype=torch.long, device=target_device)
    generated_ids: list[int] = []
    emitted_text = ""
    stopped = False
    start_time = time.perf_counter()

    was_training = model.training
    model.eval()
    try:
        with torch.amp.autocast(
            device_type=target_device.type,
            dtype=amp_dtype,
            enabled=use_amp,
        ):
            for _ in range(max_tokens):
                if stop_event is not None and stop_event.is_set():
                    stopped = True
                    break

                idx_cond = (
                    idx
                    if idx.size(1) <= model.config.max_seq_len
                    else idx[:, -model.config.max_seq_len :]
                )
                logits, _ = model(idx_cond)
                next_logits = logits[:, -1, :].float()
                next_token = sample_next_token(
                    next_logits,
                    idx,
                    temperature=float(temperature),
                    top_k=top_k_val,
                    top_p=top_p_val,
                    repetition_penalty=rep_penalty,
                )
                tid = int(next_token.item())
                if tid in stop_ids:
                    break

                generated_ids.append(tid)
                idx = torch.cat((idx, next_token), dim=1)

                full_text = str(tokenizer.decode(generated_ids, skip_special_tokens=True))
                safe_text = full_text.rstrip("\ufffd").replace("\ufffd", "")
                if len(safe_text) > len(emitted_text) and safe_text.startswith(emitted_text):
                    delta = safe_text[len(emitted_text) :]
                    emitted_text = safe_text
                    if delta:
                        yield {"type": "token", "text": delta}
    finally:
        if was_training:
            model.train()

    if generated_ids:
        final_text = str(tokenizer.decode(generated_ids, skip_special_tokens=True)).replace("\ufffd", "")
        if len(final_text) > len(emitted_text) and final_text.startswith(emitted_text):
            tail = final_text[len(emitted_text) :]
            emitted_text = final_text
            if tail:
                yield {"type": "token", "text": tail}
        elif not emitted_text and final_text:
            emitted_text = final_text
            yield {"type": "token", "text": final_text}

    elapsed = max(time.perf_counter() - start_time, 1e-6)
    num_tokens = len(generated_ids)
    tok_per_sec = float(num_tokens) / elapsed
    yield {
        "type": "done",
        "content": emitted_text.strip(),
        "raw_content": emitted_text,
        "tokens": num_tokens,
        "elapsed_sec": round(elapsed, 3),
        "tokens_per_sec": round(tok_per_sec, 1),
        "stopped": stopped,
    }


class ModelManager:
    """Thread-safe checkpoint loader with VRAM-safe hot-swapping and stop coordination."""

    def __init__(
        self,
        *,
        models_dir: str | Path = "checkpoints",
        explicit_checkpoint: str | Path | None = None,
        explicit_tokenizer: str | None = None,
        device_str: str = "auto",
        dtype_str: str = "auto",
        tokenizer_loader: Callable[[str], Any] | None = None,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.explicit_checkpoint = Path(explicit_checkpoint) if explicit_checkpoint else None
        self.explicit_tokenizer = explicit_tokenizer
        self.device, self.amp_dtype, self.use_amp, self.dtype_label = resolve_web_device_and_dtype(
            device_str, dtype_str
        )
        self._tokenizer_loader = tokenizer_loader or _default_tokenizer_loader

        self._lock = threading.RLock()
        self._stops_lock = threading.Lock()
        self._active_stops: dict[str, threading.Event] = {}

        self.model: SmallLM | None = None
        self.tokenizer: Any = None
        self.active_info: dict[str, Any] | None = None

    def list_models(self) -> list[dict[str, Any]]:
        return discover_models(self.models_dir, self.explicit_checkpoint)

    def unload_model(self) -> None:
        with self._lock:
            old_model = self.model
            self.model = None
            self.tokenizer = None
            self.active_info = None
            del old_model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def load_model(
        self,
        checkpoint_path: str | Path,
        *,
        tokenizer_path: str | None = None,
        model_id: str | None = None,
    ) -> dict[str, Any]:
        resolved_ckpt = find_latest_checkpoint(checkpoint_path)
        if resolved_ckpt is None:
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        with self._lock:
            self.request_stop()
            self.unload_model()

            model, ckpt = load_model_from_checkpoint(resolved_ckpt, device=self.device)
            resolved_tok = resolve_tokenizer_path(
                resolved_ckpt.resolve(),
                ckpt,
                explicit_tokenizer=tokenizer_path or self.explicit_tokenizer,
                models_dir=self.models_dir if self.models_dir.exists() else None,
            )
            tokenizer = self._tokenizer_loader(resolved_tok)

            num_params = int(model.num_parameters(non_embedding=False))
            active_params = int(model.num_active_parameters(non_embedding=False, include_mtp=False))
            use_moe = bool(model.config.use_moe)
            num_mtp = int(model.config.num_mtp_heads)
            resolved_id = model_id or _make_model_id(resolved_ckpt)
            info: dict[str, Any] = {
                "id": resolved_id,
                "name": _make_display_name(
                    resolved_ckpt,
                    self.models_dir if self.models_dir.exists() else None,
                ),
                "path": str(resolved_ckpt.resolve()),
                "tokenizer": resolved_tok,
                "step": ckpt.get("step"),
                "num_parameters": num_params,
                "active_parameters": active_params,
                "use_moe": use_moe,
                "num_mtp_heads": num_mtp,
                "vocab_size": int(model.config.vocab_size),
                "max_seq_len": int(model.config.max_seq_len),
                "device": str(self.device),
                "dtype": self.dtype_label,
                "badge": _build_model_badge(
                    num_params,
                    active_params,
                    use_moe,
                    self.device,
                    self.dtype_label,
                ),
            }

            self.model = model
            self.tokenizer = tokenizer
            self.active_info = info
            return info

    def select_model(self, model_id: str | None = None, path: str | None = None) -> dict[str, Any]:
        models = self.list_models()
        target: dict[str, Any] | None = None
        if model_id:
            for item in models:
                if item["id"] == model_id:
                    target = item
                    break
            if target is None:
                raise FileNotFoundError(f"Unknown model id: {model_id}")
            return self.load_model(target["path"], model_id=target["id"])

        if path:
            candidate = Path(path).resolve()
            for item in models:
                if Path(item["path"]).resolve() == candidate:
                    target = item
                    break
            if target is None:
                raise FileNotFoundError(f"Model path is not in discovered checkpoints: {path}")
            return self.load_model(target["path"], model_id=target["id"])

        raise ValueError("Either model_id or path must be provided.")

    def register_stop_event(self, request_id: str) -> threading.Event:
        ev = threading.Event()
        with self._stops_lock:
            self._active_stops[request_id] = ev
        return ev

    def unregister_stop_event(self, request_id: str) -> None:
        with self._stops_lock:
            self._active_stops.pop(request_id, None)

    def request_stop(self, request_id: str | None = None) -> bool:
        with self._stops_lock:
            if request_id is not None:
                ev = self._active_stops.get(request_id)
                if ev is None:
                    return False
                ev.set()
                return True
            if not self._active_stops:
                return False
            for ev in self._active_stops.values():
                ev.set()
            return True

    def get_snapshot(self) -> tuple[SmallLM, Any, dict[str, Any]]:
        with self._lock:
            if self.model is None or self.tokenizer is None or self.active_info is None:
                raise RuntimeError("モデルがまだ読み込まれていません。チェックポイントを選択してください。")
            return self.model, self.tokenizer, dict(self.active_info)


def _auto_title(text: str, max_len: int = 28) -> str:
    for line in text.splitlines():
        cleaned = line.strip()
        if cleaned:
            return cleaned if len(cleaned) <= max_len else f"{cleaned[:max_len]}…"
    return "新しいチャット"


class ConversationStore:
    """Thread-safe JSON persistence for local web chat threads."""

    def __init__(self, path: str | Path = "chat_history/conversations.json") -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        self._conversations: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            self._conversations = {}
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            items = data.get("conversations", []) if isinstance(data, dict) else []
            self._conversations = {
                str(item["id"]): item
                for item in items
                if isinstance(item, dict) and "id" in item
            }
        except Exception:
            self._conversations = {}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        ordered = sorted(
            self._conversations.values(),
            key=lambda c: c.get("updated_at", ""),
            reverse=True,
        )
        payload = {"version": 1, "conversations": ordered}
        tmp_path = self.path.parent / f".{self.path.name}.{uuid.uuid4().hex}.tmp"
        try:
            with tmp_path.open("w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, self.path)
        finally:
            tmp_path.unlink(missing_ok=True)

    def _summary(self, conv: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": conv["id"],
            "title": conv.get("title", "新しいチャット"),
            "created_at": conv.get("created_at"),
            "updated_at": conv.get("updated_at"),
            "message_count": len(conv.get("messages", [])),
        }

    def list_conversations(self) -> list[dict[str, Any]]:
        with self._lock:
            ordered = sorted(
                self._conversations.values(),
                key=lambda c: c.get("updated_at", ""),
                reverse=True,
            )
            return [self._summary(c) for c in ordered]

    def create_conversation(self, title: str = "新しいチャット") -> dict[str, Any]:
        now = _utc_now_iso()
        conv_id = uuid.uuid4().hex[:12]
        conv: dict[str, Any] = {
            "id": conv_id,
            "title": title,
            "created_at": now,
            "updated_at": now,
            "messages": [],
        }
        with self._lock:
            self._conversations[conv_id] = conv
            self._save()
            return json.loads(json.dumps(conv))

    def get_conversation(self, conv_id: str) -> dict[str, Any] | None:
        with self._lock:
            conv = self._conversations.get(conv_id)
            if conv is None:
                return None
            return json.loads(json.dumps(conv))

    def ensure_conversation(self, conv_id: str | None) -> dict[str, Any]:
        with self._lock:
            if conv_id and conv_id in self._conversations:
                return json.loads(json.dumps(self._conversations[conv_id]))
            return self.create_conversation()

    def delete_conversation(self, conv_id: str) -> bool:
        with self._lock:
            if conv_id not in self._conversations:
                return False
            del self._conversations[conv_id]
            self._save()
            return True

    def clear_all(self) -> None:
        with self._lock:
            self._conversations.clear()
            self._save()

    def get_history_pairs(
        self,
        conv_id: str,
        max_turns: int = 8,
    ) -> list[tuple[str, str]]:
        with self._lock:
            conv = self._conversations.get(conv_id)
            if conv is None:
                return []
            msgs = conv.get("messages", [])
            pairs: list[tuple[str, str]] = []
            pending_user: str | None = None
            for msg in msgs:
                role = msg.get("role")
                content = str(msg.get("content", ""))
                if role == "user":
                    pending_user = content
                elif role == "assistant" and pending_user is not None:
                    pairs.append((pending_user, content))
                    pending_user = None
            if max_turns > 0 and len(pairs) > max_turns:
                pairs = pairs[-max_turns:]
            return pairs

    def append_user_message(
        self,
        conv_id: str,
        content: str,
        *,
        one_shot: bool = False,
    ) -> dict[str, Any]:
        now = _utc_now_iso()
        msg = {
            "id": uuid.uuid4().hex[:10],
            "role": "user",
            "content": content,
            "one_shot": bool(one_shot),
            "created_at": now,
        }
        with self._lock:
            conv = self._conversations[conv_id]
            if not conv.get("messages") and conv.get("title", "新しいチャット") == "新しいチャット":
                conv["title"] = _auto_title(content)
            conv.setdefault("messages", []).append(msg)
            conv["updated_at"] = now
            self._save()
            return dict(msg)

    def append_assistant_message(
        self,
        conv_id: str,
        content: str,
        *,
        model_name: str | None = None,
        tokens: int = 0,
        elapsed_sec: float = 0.0,
        tokens_per_sec: float = 0.0,
        stopped: bool = False,
        one_shot: bool = False,
        history_turns_used: int = 0,
    ) -> dict[str, Any]:
        now = _utc_now_iso()
        msg = {
            "id": uuid.uuid4().hex[:10],
            "role": "assistant",
            "content": content,
            "model_name": model_name,
            "tokens": int(tokens),
            "elapsed_sec": float(elapsed_sec),
            "tokens_per_sec": float(tokens_per_sec),
            "stopped": bool(stopped),
            "one_shot": bool(one_shot),
            "history_turns_used": int(history_turns_used),
            "created_at": now,
        }
        with self._lock:
            conv = self._conversations.get(conv_id)
            if conv is not None:
                conv.setdefault("messages", []).append(msg)
                conv["updated_at"] = now
                self._save()
        return msg

    def pop_last_assistant_for_regenerate(
        self,
        conv_id: str,
    ) -> tuple[str, list[tuple[str, str]], bool]:
        """Remove trailing assistant message and return (last_user_msg, prior_pairs, one_shot)."""
        with self._lock:
            conv = self._conversations.get(conv_id)
            if conv is None:
                raise KeyError(f"Conversation not found: {conv_id}")
            msgs = conv.get("messages", [])
            if not msgs:
                raise ValueError("やり直すメッセージがありません。")

            if msgs and msgs[-1].get("role") == "assistant":
                msgs.pop()

            if not msgs or msgs[-1].get("role") != "user":
                raise ValueError("直前のユーザーメッセージが見つかりません。")

            last_user = msgs[-1]
            user_text = str(last_user.get("content", ""))
            user_one_shot = bool(last_user.get("one_shot", False))

            pairs: list[tuple[str, str]] = []
            pending_user: str | None = None
            for msg in msgs[:-1]:
                role = msg.get("role")
                content = str(msg.get("content", ""))
                if role == "user":
                    pending_user = content
                elif role == "assistant" and pending_user is not None:
                    pairs.append((pending_user, content))
                    pending_user = None

            conv["updated_at"] = _utc_now_iso()
            self._save()
            return user_text, pairs, user_one_shot


class SelectModelRequest(BaseModel):
    model_id: str | None = None
    path: str | None = None


class CreateConversationRequest(BaseModel):
    title: str | None = None


class ChatStreamRequest(BaseModel):
    conversation_id: str | None = None
    message: str = ""
    one_shot: bool = False
    regenerate: bool = False
    temperature: float = Field(default=0.7, ge=0.0, le=3.0)
    top_k: int = Field(default=40, ge=0, le=500)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    max_new_tokens: int = Field(default=256, ge=1, le=2048)
    repetition_penalty: float = Field(default=1.1, gt=0.0, le=3.0)
    max_history_turns: int = Field(default=6, ge=0, le=50)
    request_id: str | None = None


class StopRequest(BaseModel):
    request_id: str | None = None


def _format_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(
    manager: ModelManager,
    store: ConversationStore,
    static_index: Path | None = None,
) -> FastAPI:
    """Create the FastAPI application for the local Gemini-style chat GUI."""
    index_path = static_index or _STATIC_INDEX
    app = FastAPI(title="small-llm-lab Web Chat")
    app.state.manager = manager
    app.state.store = store

    @app.get("/")
    async def serve_index():
        if index_path.is_file():
            return FileResponse(index_path, media_type="text/html; charset=utf-8")
        return HTMLResponse(
            "<h1>small-llm-lab Web Chat</h1><p>src/static/index.html not found.</p>",
            status_code=500,
        )

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "device": str(manager.device),
            "dtype": manager.dtype_label,
            "model_loaded": manager.active_info is not None,
        }

    @app.get("/api/models")
    async def list_models() -> dict[str, Any]:
        return {
            "models": manager.list_models(),
            "active_model": manager.active_info,
        }

    @app.post("/api/models/select")
    async def select_model(req: SelectModelRequest) -> dict[str, Any]:
        try:
            active = await asyncio.to_thread(
                manager.select_model,
                model_id=req.model_id,
                path=req.path,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"モデルの読み込みに失敗しました: {exc}") from exc

        return {
            "active_model": active,
            "models": manager.list_models(),
        }

    @app.get("/api/conversations")
    async def list_conversations() -> dict[str, Any]:
        return {"conversations": store.list_conversations()}

    @app.post("/api/conversations")
    async def create_conversation(req: CreateConversationRequest | None = None) -> dict[str, Any]:
        title = (req.title.strip() if req and req.title else "") or "新しいチャット"
        return store.create_conversation(title=title)

    @app.get("/api/conversations/{conv_id}")
    async def get_conversation(conv_id: str) -> dict[str, Any]:
        conv = store.get_conversation(conv_id)
        if conv is None:
            raise HTTPException(status_code=404, detail="会話が見つかりません。")
        return conv

    @app.delete("/api/conversations/{conv_id}")
    async def delete_conversation(conv_id: str) -> dict[str, Any]:
        deleted = store.delete_conversation(conv_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="会話が見つかりません。")
        return {"deleted": True, "id": conv_id}

    @app.delete("/api/conversations")
    async def clear_conversations() -> dict[str, Any]:
        store.clear_all()
        return {"cleared": True}

    @app.post("/api/chat/stop")
    async def stop_generation(req: StopRequest | None = None) -> dict[str, Any]:
        req_id = req.request_id if req else None
        signaled = manager.request_stop(req_id)
        return {"stopped": signaled, "request_id": req_id}

    @app.post("/api/chat/stream")
    async def chat_stream(req: ChatStreamRequest, request: Request) -> StreamingResponse:
        try:
            model, tokenizer, active_info = manager.get_snapshot()
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        if req.regenerate:
            if not req.conversation_id:
                raise HTTPException(status_code=400, detail="conversation_id が必要です。")
            try:
                user_text, prior_pairs, _ = store.pop_last_assistant_for_regenerate(
                    req.conversation_id
                )
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            conv_id = req.conversation_id
        else:
            user_text = req.message.strip()
            if not user_text:
                raise HTTPException(status_code=400, detail="メッセージを入力してください。")
            conv = store.ensure_conversation(req.conversation_id)
            conv_id = str(conv["id"])
            prior_pairs = store.get_history_pairs(conv_id, max_turns=req.max_history_turns)
            store.append_user_message(conv_id, user_text, one_shot=req.one_shot)

        effective_history = [] if req.one_shot else prior_pairs
        if req.max_history_turns > 0 and len(effective_history) > req.max_history_turns:
            effective_history = effective_history[-req.max_history_turns :]
        history_turns_used = len(effective_history)

        request_id = (req.request_id or "").strip() or uuid.uuid4().hex[:12]
        stop_event = manager.register_stop_event(request_id)
        conv_snapshot = store.get_conversation(conv_id)
        conv_title = conv_snapshot.get("title", "新しいチャット") if conv_snapshot else "新しいチャット"

        async def _event_generator() -> AsyncIterator[str]:
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()

            def _push(event_name: str, payload: dict[str, Any]) -> None:
                loop.call_soon_threadsafe(queue.put_nowait, (event_name, payload))

            def _worker() -> None:
                try:
                    done_payload: dict[str, Any] | None = None
                    for item in stream_reply_tokens(
                        model,
                        tokenizer,
                        user_text,
                        history=effective_history,
                        max_new_tokens=req.max_new_tokens,
                        temperature=req.temperature,
                        top_k=req.top_k if req.top_k > 0 else None,
                        top_p=req.top_p if 0.0 < req.top_p < 1.0 else None,
                        repetition_penalty=req.repetition_penalty,
                        device=manager.device,
                        amp_dtype=manager.amp_dtype,
                        use_amp=manager.use_amp,
                        stop_event=stop_event,
                    ):
                        if item["type"] == "token":
                            _push("token", {"text": item["text"], "request_id": request_id})
                        elif item["type"] == "done":
                            done_payload = item

                    if done_payload is not None:
                        saved = store.append_assistant_message(
                            conv_id,
                            done_payload["content"],
                            model_name=active_info.get("name"),
                            tokens=done_payload["tokens"],
                            elapsed_sec=done_payload["elapsed_sec"],
                            tokens_per_sec=done_payload["tokens_per_sec"],
                            stopped=done_payload["stopped"],
                            one_shot=req.one_shot,
                            history_turns_used=history_turns_used,
                        )
                        _push(
                            "done",
                            {
                                "request_id": request_id,
                                "conversation_id": conv_id,
                                "message_id": saved["id"],
                                "title": conv_title,
                                "content": done_payload["content"],
                                "tokens": done_payload["tokens"],
                                "elapsed_sec": done_payload["elapsed_sec"],
                                "tokens_per_sec": done_payload["tokens_per_sec"],
                                "stopped": done_payload["stopped"],
                                "one_shot": req.one_shot,
                                "history_turns_used": history_turns_used,
                                "model_name": active_info.get("name"),
                            },
                        )
                except Exception as exc:
                    _push("error", {"request_id": request_id, "message": str(exc)})
                finally:
                    manager.unregister_stop_event(request_id)
                    loop.call_soon_threadsafe(queue.put_nowait, None)

            worker = threading.Thread(target=_worker, name=f"web-chat-{request_id}", daemon=True)
            yield _format_sse(
                "start",
                {
                    "request_id": request_id,
                    "conversation_id": conv_id,
                    "title": conv_title,
                    "one_shot": req.one_shot,
                    "history_turns_used": history_turns_used,
                    "model_name": active_info.get("name"),
                    "model_badge": active_info.get("badge"),
                },
            )
            worker.start()

            try:
                while True:
                    try:
                        item = await asyncio.wait_for(queue.get(), timeout=0.1)
                    except asyncio.TimeoutError:
                        if await request.is_disconnected():
                            stop_event.set()
                        continue
                    if item is None:
                        break
                    ev_name, ev_payload = item
                    yield _format_sse(ev_name, ev_payload)
            finally:
                stop_event.set()
                worker.join(timeout=5.0)
                manager.unregister_stop_event(request_id)

        return StreamingResponse(
            _event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return app


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Local Gemini-style Web Chat GUI for small-llm-lab (Dense & MoE+MTP)."
    )
    parser.add_argument(
        "--models-dir",
        type=str,
        default="checkpoints",
        help="Directory scanned recursively for model checkpoints (*.pt).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Explicit checkpoint .pt file or directory to load on startup.",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        help="Explicit tokenizer directory/name (overrides auto-resolution).",
    )
    parser.add_argument(
        "--history-file",
        type=str,
        default="chat_history/conversations.json",
        help="Path to local JSON file storing conversation threads.",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        help="Precision: auto (default), bf16, fp16, or fp32.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--open-browser",
        action="store_true",
        help="Automatically open the default browser on startup.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    set_seed(args.seed)

    manager = ModelManager(
        models_dir=args.models_dir,
        explicit_checkpoint=args.checkpoint,
        explicit_tokenizer=args.tokenizer,
        device_str=args.device,
        dtype_str=args.dtype,
    )
    store = ConversationStore(args.history_file)

    models = manager.list_models()
    startup_target = args.checkpoint or (models[0]["path"] if models else None)
    if startup_target:
        try:
            info = manager.load_model(startup_target)
            print(f"[web_chat] Loaded model: {info['name']} | {info['badge']}", flush=True)
        except Exception as exc:
            print(
                f"[web_chat] Warning: Failed to load initial checkpoint '{startup_target}': {exc}",
                flush=True,
            )
    else:
        print(
            f"[web_chat] No checkpoints found in '{args.models_dir}'. "
            "Add a .pt file and click refresh in the UI.",
            flush=True,
        )

    app = create_app(manager, store)

    open_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    url = f"http://{open_host}:{args.port}"
    print(f"[web_chat] Starting local server at {url} (Ctrl+C to stop)", flush=True)

    if args.open_browser:
        timer = threading.Timer(0.8, lambda: webbrowser.open(url))
        timer.daemon = True
        timer.start()

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
