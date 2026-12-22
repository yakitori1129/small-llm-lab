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
from typing import Any, Literal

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
from src.model import MoEMLP, SmallLM, sample_next_token_with_probs
from src.train import resolve_device_and_dtype, set_seed

_STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")
_SP_BYTE_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")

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


def _build_gpt2_byte_decoder() -> dict[str, int]:
    """Build inverse mapping for Hugging Face ByteLevel BPE unicode characters."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_BYTE_DECODER = _build_gpt2_byte_decoder()


def format_token_label(tokenizer: Any, token_id: int) -> str:
    """Format a single token ID for inspector display without UTF-8 mojibake.

    Split multi-byte UTF-8 pieces are rendered as ``<byte: 0x..>`` so users can
    distinguish individual byte tokens cleanly.
    """
    tid = int(token_id)
    try:
        decoded = str(tokenizer.decode([tid], skip_special_tokens=False))
    except Exception:
        decoded = "\ufffd"

    if "\ufffd" not in decoded:
        return decoded

    raw_tok: str | None = None
    if hasattr(tokenizer, "convert_ids_to_tokens"):
        try:
            candidate = tokenizer.convert_ids_to_tokens(tid)
            if isinstance(candidate, str):
                raw_tok = candidate
        except Exception:
            raw_tok = None

    if raw_tok is not None:
        sp_match = _SP_BYTE_RE.match(raw_tok)
        if sp_match:
            return f"<byte: 0x{sp_match.group(1).upper()}>"
        if raw_tok and all(ch in _BYTE_DECODER for ch in raw_tok):
            hex_bytes = " ".join(f"0x{_BYTE_DECODER[ch]:02X}" for ch in raw_tok)
            return f"<byte: {hex_bytes}>"

    return f"<byte: id={tid}>"


class MoERoutingCapture:
    """Collect per-layer MoE router choices during inference via temporary forward hooks."""

    def __init__(self, model: SmallLM) -> None:
        self.model = model
        self.enabled = bool(getattr(model.config, "use_moe", False))
        self.num_experts = int(getattr(model.config, "num_routed_experts", 0)) if self.enabled else 0
        self.top_k = int(getattr(model.config, "moe_top_k", 0)) if self.enabled else 0
        self.total_tokens = 0
        self._handles: list[Any] = []
        self._layer_indices: list[int] = []
        self._latest_step: dict[int, tuple[list[int], list[float]]] = {}
        self._counts: dict[int, list[int]] = {}
        self._weight_sums: dict[int, list[float]] = {}

    def __enter__(self) -> MoERoutingCapture:
        if not self.enabled or not hasattr(self.model, "layers"):
            self.enabled = False
            return self

        for layer_idx, layer in enumerate(self.model.layers):
            mlp = getattr(layer, "mlp", None)
            if isinstance(mlp, MoEMLP):
                self._layer_indices.append(layer_idx)
                self._counts[layer_idx] = [0] * mlp.num_routed_experts
                self._weight_sums[layer_idx] = [0.0] * mlp.num_routed_experts

                def _make_hook(l_idx: int, moe_mod: MoEMLP):
                    def _hook(_mod: Any, _inp: Any, out: torch.Tensor) -> None:
                        with torch.no_grad():
                            last_logits = out[-1:].float()
                            scores = torch.sigmoid(last_logits)
                            choice = scores + moe_mod.expert_bias.unsqueeze(0)
                            k = min(moe_mod.top_k, moe_mod.num_routed_experts)
                            topk_idx = torch.topk(choice, k=k, dim=-1).indices[0]
                            topk_raw = scores[0].gather(dim=0, index=topk_idx)
                            topk_w = (
                                topk_raw / (topk_raw.sum() + 1e-9)
                            ) * moe_mod.routed_scaling_factor
                            self._latest_step[l_idx] = (
                                [int(i) for i in topk_idx.tolist()],
                                [float(w) for w in topk_w.tolist()],
                            )

                    return _hook

                self._handles.append(mlp.router.register_forward_hook(_make_hook(layer_idx, mlp)))

        if not self._layer_indices:
            self.enabled = False
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._latest_step.clear()

    def clear_pending(self) -> None:
        self._latest_step.clear()

    def commit_step(self) -> dict[str, Any] | None:
        if not self.enabled or not self._latest_step:
            self._latest_step.clear()
            return None

        self.total_tokens += 1
        agg_counts: dict[int, int] = {}
        agg_weights: dict[int, float] = {}
        layer_entries: list[dict[str, Any]] = []

        for l_idx in self._layer_indices:
            step_data = self._latest_step.get(l_idx)
            if step_data is None:
                continue
            experts, weights = step_data
            layer_entries.append(
                {
                    "layer": l_idx,
                    "experts": experts,
                    "weights": [round(w, 4) for w in weights],
                }
            )
            for eid, w in zip(experts, weights):
                if 0 <= eid < len(self._counts[l_idx]):
                    self._counts[l_idx][eid] += 1
                    self._weight_sums[l_idx][eid] += w
                agg_counts[eid] = agg_counts.get(eid, 0) + 1
                agg_weights[eid] = agg_weights.get(eid, 0.0) + w

        self._latest_step.clear()
        top_experts = [
            {
                "expert": eid,
                "count": cnt,
                "avg_weight": round(agg_weights[eid] / max(1, cnt), 4),
            }
            for eid, cnt in sorted(
                agg_counts.items(),
                key=lambda kv: (-kv[1], -agg_weights[kv[0]], kv[0]),
            )
        ]
        return {"top_experts": top_experts, "layers": layer_entries}

    def build_summary(self) -> dict[str, Any] | None:
        if not self.enabled or not self._layer_indices:
            return None

        layers_summary: list[dict[str, Any]] = []
        for l_idx in self._layer_indices:
            counts = self._counts[l_idx]
            w_sums = self._weight_sums[l_idx]
            avg_weights = [
                round(w_sums[i] / counts[i], 4) if counts[i] > 0 else 0.0
                for i in range(len(counts))
            ]
            layers_summary.append(
                {
                    "layer": l_idx,
                    "counts": list(counts),
                    "avg_weights": avg_weights,
                }
            )
        return {
            "num_experts": self.num_experts,
            "top_k": self.top_k,
            "total_tokens": self.total_tokens,
            "layers": layers_summary,
        }


def _prepare_prompt_and_stop_ids(
    tokenizer: Any,
    history: list[tuple[str, str]],
    user_message: str,
    max_seq_len: int,
    mode: str = "chat",
) -> tuple[list[int], set[int]]:
    """Build prompt IDs for chat mode (<|user|>...<|assistant|>) or raw completion mode."""
    max_prompt_tokens = max(3, max_seq_len - 1)
    if str(mode).lower() == "completion":
        prompt_ids = encode_no_special(tokenizer, user_message)
        if len(prompt_ids) > max_prompt_tokens:
            prompt_ids = prompt_ids[-max_prompt_tokens:]
        if not prompt_ids:
            eos_fallback = getattr(tokenizer, "eos_token_id", None)
            prompt_ids = [int(eos_fallback) if eos_fallback is not None else 0]
        stop_ids: set[int] = set()
        tok_eos = getattr(tokenizer, "eos_token_id", None)
        if tok_eos is not None:
            stop_ids.add(int(tok_eos))
        try:
            special_ids = get_special_token_ids(tokenizer)
            stop_ids.add(int(special_ids["eos_id"]))
        except ValueError:
            pass
        return prompt_ids, stop_ids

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
        stop_ids = set()
        tok_eos = getattr(tokenizer, "eos_token_id", None)
        if tok_eos is not None:
            stop_ids.add(int(tok_eos))
        return prompt_ids, stop_ids


def _make_torch_generator(device: torch.device, seed: int | None) -> torch.Generator | None:
    if seed is None:
        return None
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    return gen


def stream_reply_tokens(
    model: SmallLM,
    tokenizer: Any,
    user_message: str,
    *,
    history: list[tuple[str, str]] | None = None,
    mode: str = "chat",
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_k: int | None = 40,
    top_p: float | None = 0.9,
    repetition_penalty: float = 1.1,
    seed: int | None = None,
    prefix_token_ids: list[int] | None = None,
    prefix_token_probs: list[dict[str, Any]] | None = None,
    top_n: int = 5,
    device: torch.device | None = None,
    amp_dtype: torch.dtype = torch.float32,
    use_amp: bool = False,
    stop_event: threading.Event | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield incremental UTF-8-safe token deltas, probability Top-5 metadata, MoE stats, and done summary."""
    target_device = device or next(model.parameters()).device
    resolved_mode = "completion" if str(mode).lower() == "completion" else "chat"
    effective_history = [] if resolved_mode == "completion" else (history or [])
    prompt_ids, stop_ids = _prepare_prompt_and_stop_ids(
        tokenizer,
        history=effective_history,
        user_message=user_message,
        max_seq_len=model.config.max_seq_len,
        mode=resolved_mode,
    )

    top_k_val = int(top_k) if top_k is not None and int(top_k) > 0 else None
    top_p_val = float(top_p) if top_p is not None and 0.0 < float(top_p) < 1.0 else None
    rep_penalty = float(repetition_penalty)
    max_tokens = max(1, int(max_new_tokens))
    gen = _make_torch_generator(target_device, seed)

    generated_ids: list[int] = []
    token_probs_list: list[dict[str, Any]] = []
    emitted_text = ""
    stopped = False
    prefix_hit_stop = False
    start_time = time.perf_counter()

    # Replay fixed prefix tokens first for What-if branching.
    if prefix_token_ids:
        for p_idx, raw_tid in enumerate(prefix_token_ids):
            tid = int(raw_tid)
            if tid in stop_ids:
                prefix_hit_stop = True
                break
            generated_ids.append(tid)
            full_text = str(tokenizer.decode(generated_ids, skip_special_tokens=True))
            safe_text = full_text.rstrip("\ufffd").replace("\ufffd", "")
            delta = ""
            if len(safe_text) > len(emitted_text) and safe_text.startswith(emitted_text):
                delta = safe_text[len(emitted_text) :]
                emitted_text = safe_text

            if prefix_token_probs and p_idx < len(prefix_token_probs):
                base_meta = dict(prefix_token_probs[p_idx])
                base_meta["index"] = p_idx
                base_meta["token_id"] = tid
                base_meta["text"] = delta
                base_meta.setdefault("token_str", format_token_label(tokenizer, tid))
                token_info = base_meta
            else:
                token_info = {
                    "index": p_idx,
                    "token_id": tid,
                    "text": delta,
                    "token_str": format_token_label(tokenizer, tid),
                    "prob": 1.0,
                    "top5": [
                        {
                            "token_id": tid,
                            "token_str": format_token_label(tokenizer, tid),
                            "prob": 1.0,
                        }
                    ],
                    "branched": p_idx == len(prefix_token_ids) - 1,
                }
            token_probs_list.append(token_info)
            yield {"type": "token", "text": delta, "token_info": token_info}

    remaining_tokens = max(0, max_tokens - len(generated_ids)) if prefix_token_ids else max_tokens
    idx = torch.tensor([prompt_ids + generated_ids], dtype=torch.long, device=target_device)

    was_training = model.training
    model.eval()
    moe_stats: dict[str, Any] | None = None
    try:
        with torch.inference_mode(), MoERoutingCapture(model) as capture:
            with torch.amp.autocast(
                device_type=target_device.type,
                dtype=amp_dtype,
                enabled=use_amp,
            ):
                if not prefix_hit_stop:
                    for _ in range(remaining_tokens):
                        if stop_event is not None and stop_event.is_set():
                            stopped = True
                            break

                        capture.clear_pending()
                        idx_cond = (
                            idx
                            if idx.size(1) <= model.config.max_seq_len
                            else idx[:, -model.config.max_seq_len :]
                        )
                        logits, _ = model(idx_cond)
                        next_logits = logits[:, -1, :].float()
                        next_token, chosen_prob, top_candidates = sample_next_token_with_probs(
                            next_logits,
                            idx,
                            temperature=float(temperature),
                            top_k=top_k_val,
                            top_p=top_p_val,
                            repetition_penalty=rep_penalty,
                            top_n=top_n,
                            generator=gen,
                        )
                        tid = int(next_token.item())
                        if tid in stop_ids:
                            capture.clear_pending()
                            break

                        token_moe = capture.commit_step()
                        generated_ids.append(tid)
                        idx = torch.cat((idx, next_token), dim=1)

                        full_text = str(tokenizer.decode(generated_ids, skip_special_tokens=True))
                        safe_text = full_text.rstrip("\ufffd").replace("\ufffd", "")
                        delta = ""
                        if len(safe_text) > len(emitted_text) and safe_text.startswith(emitted_text):
                            delta = safe_text[len(emitted_text) :]
                            emitted_text = safe_text

                        token_info: dict[str, Any] = {
                            "index": len(generated_ids) - 1,
                            "token_id": tid,
                            "text": delta,
                            "token_str": format_token_label(tokenizer, tid),
                            "prob": round(chosen_prob, 5),
                            "top5": [
                                {
                                    "token_id": cid,
                                    "token_str": format_token_label(tokenizer, cid),
                                    "prob": round(cp, 5),
                                }
                                for cid, cp in top_candidates
                            ],
                        }
                        if token_moe is not None:
                            token_info["moe_experts"] = token_moe

                        token_probs_list.append(token_info)
                        yield {"type": "token", "text": delta, "token_info": token_info}

            moe_stats = capture.build_summary()
    finally:
        if was_training:
            model.train()

    if generated_ids:
        final_text = str(tokenizer.decode(generated_ids, skip_special_tokens=True)).replace("\ufffd", "")
        if len(final_text) > len(emitted_text) and final_text.startswith(emitted_text):
            tail = final_text[len(emitted_text) :]
            emitted_text = final_text
            if tail:
                if token_probs_list:
                    token_probs_list[-1]["text"] = token_probs_list[-1].get("text", "") + tail
                yield {"type": "token", "text": tail}
        elif not emitted_text and final_text:
            emitted_text = final_text
            if token_probs_list:
                token_probs_list[-1]["text"] = token_probs_list[-1].get("text", "") + final_text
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
        "token_probs": token_probs_list,
        "moe_stats": moe_stats,
        "mode": resolved_mode,
        "seed": seed,
        "prompt_text": user_message,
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
        self._arena_cache: dict[str, tuple[SmallLM, Any, dict[str, Any]]] = {}

    def list_models(self) -> list[dict[str, Any]]:
        return discover_models(self.models_dir, self.explicit_checkpoint)

    def _clear_cuda_cache(self) -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def clear_arena_cache(self) -> None:
        with self._lock:
            self._arena_cache.clear()
            self._clear_cuda_cache()

    def unload_model(self) -> None:
        with self._lock:
            old_model = self.model
            self.model = None
            self.tokenizer = None
            self.active_info = None
            self._arena_cache.clear()
            del old_model
            self._clear_cuda_cache()

    def _build_model_info(
        self,
        resolved_ckpt: Path,
        model: SmallLM,
        ckpt: dict[str, Any],
        resolved_tok: str,
        *,
        model_id: str | None = None,
    ) -> dict[str, Any]:
        num_params = int(model.num_parameters(non_embedding=False))
        active_params = int(model.num_active_parameters(non_embedding=False, include_mtp=False))
        use_moe = bool(model.config.use_moe)
        num_mtp = int(model.config.num_mtp_heads)
        resolved_id = model_id or _make_model_id(resolved_ckpt)
        return {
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

    def _load_bundle(
        self,
        checkpoint_path: str | Path,
        *,
        tokenizer_path: str | None = None,
        model_id: str | None = None,
    ) -> tuple[SmallLM, Any, dict[str, Any]]:
        resolved_ckpt = find_latest_checkpoint(checkpoint_path)
        if resolved_ckpt is None:
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        with torch.inference_mode():
            model, ckpt = load_model_from_checkpoint(resolved_ckpt, device=self.device)
        resolved_tok = resolve_tokenizer_path(
            resolved_ckpt.resolve(),
            ckpt,
            explicit_tokenizer=tokenizer_path or self.explicit_tokenizer,
            models_dir=self.models_dir if self.models_dir.exists() else None,
        )
        tokenizer = self._tokenizer_loader(resolved_tok)
        info = self._build_model_info(
            resolved_ckpt,
            model,
            ckpt,
            resolved_tok,
            model_id=model_id,
        )
        return model, tokenizer, info

    def _find_model_entry(self, model_id: str | None = None, path: str | None = None) -> dict[str, Any]:
        models = self.list_models()
        if model_id:
            for item in models:
                if item["id"] == model_id:
                    return item
            raise FileNotFoundError(f"Unknown model id: {model_id}")
        if path:
            candidate = Path(path).resolve()
            for item in models:
                if Path(item["path"]).resolve() == candidate:
                    return item
            raise FileNotFoundError(f"Model path is not in discovered checkpoints: {path}")
        raise ValueError("Either model_id or path must be provided.")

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
            model, tokenizer, info = self._load_bundle(
                resolved_ckpt,
                tokenizer_path=tokenizer_path,
                model_id=model_id,
            )
            self.model = model
            self.tokenizer = tokenizer
            self.active_info = info
            return info

    def load_model_standalone(self, model_id: str) -> tuple[SmallLM, Any, dict[str, Any]]:
        """Load a model by ID for arena sequential mode without retaining extra VRAM."""
        entry = self._find_model_entry(model_id=model_id)
        return self._load_bundle(entry["path"], model_id=entry["id"])

    def prepare_arena_pair(
        self,
        left_model_id: str,
        right_model_id: str,
    ) -> tuple[Literal["concurrent", "sequential"], dict[str, tuple[SmallLM, Any, dict[str, Any]]] | None]:
        """Load both arena models if VRAM permits; otherwise fall back cleanly to sequential mode."""
        left_entry = self._find_model_entry(model_id=left_model_id)
        right_entry = self._find_model_entry(model_id=right_model_id)

        with self._lock:
            try:
                if left_entry["id"] == right_entry["id"]:
                    if self.active_info and self.active_info.get("id") == left_entry["id"] and self.model is not None:
                        bundle = (self.model, self.tokenizer, dict(self.active_info))
                    elif left_entry["id"] in self._arena_cache:
                        bundle = self._arena_cache[left_entry["id"]]
                    else:
                        self._arena_cache.clear()
                        self._clear_cuda_cache()
                        bundle = self._load_bundle(left_entry["path"], model_id=left_entry["id"])
                        self._arena_cache[left_entry["id"]] = bundle
                    return "concurrent", {"left": bundle, "right": bundle}

                # Reuse active model or cached arena entries where possible.
                def _get_or_load(entry: dict[str, Any]) -> tuple[SmallLM, Any, dict[str, Any]]:
                    eid = entry["id"]
                    if self.active_info and self.active_info.get("id") == eid and self.model is not None:
                        return (self.model, self.tokenizer, dict(self.active_info))
                    if eid in self._arena_cache:
                        return self._arena_cache[eid]
                    bundle = self._load_bundle(entry["path"], model_id=eid)
                    self._arena_cache[eid] = bundle
                    return bundle

                # Drop stale cached models not in the requested pair before loading new ones.
                keep_ids = {left_entry["id"], right_entry["id"]}
                stale = [k for k in list(self._arena_cache.keys()) if k not in keep_ids]
                if stale:
                    for k in stale:
                        del self._arena_cache[k]
                    self._clear_cuda_cache()

                left_bundle = _get_or_load(left_entry)
                right_bundle = _get_or_load(right_entry)
                return "concurrent", {"left": left_bundle, "right": right_bundle}
            except RuntimeError as exc:
                is_oom = isinstance(exc, torch.cuda.OutOfMemoryError) or (
                    "out of memory" in str(exc).lower()
                )
                if not is_oom:
                    raise
                self.model = None
                self.tokenizer = None
                self.active_info = None
                self._arena_cache.clear()
                self._clear_cuda_cache()
                return "sequential", None

    def select_model(self, model_id: str | None = None, path: str | None = None) -> dict[str, Any]:
        target = self._find_model_entry(model_id=model_id, path=path)
        return self.load_model(target["path"], model_id=target["id"])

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
        mode: str = "chat",
    ) -> dict[str, Any]:
        now = _utc_now_iso()
        msg = {
            "id": uuid.uuid4().hex[:10],
            "role": "user",
            "content": content,
            "one_shot": bool(one_shot),
            "mode": "completion" if str(mode).lower() == "completion" else "chat",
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
        mode: str = "chat",
        seed: int | None = None,
        token_probs: list[dict[str, Any]] | None = None,
        moe_stats: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = _utc_now_iso()
        msg: dict[str, Any] = {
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
            "mode": "completion" if str(mode).lower() == "completion" else "chat",
            "seed": seed,
            "created_at": now,
        }
        if token_probs is not None:
            msg["token_probs"] = token_probs
        if moe_stats is not None:
            msg["moe_stats"] = moe_stats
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

    def prepare_branch(
        self,
        conv_id: str,
        message_id: str | None,
        token_index: int,
        new_token_id: int,
    ) -> tuple[str, list[tuple[str, str]], str, bool, list[int], list[dict[str, Any]]]:
        """Prepare a What-if branch starting at ``token_index`` with ``new_token_id``."""
        with self._lock:
            conv = self._conversations.get(conv_id)
            if conv is None:
                raise KeyError(f"Conversation not found: {conv_id}")
            msgs = conv.get("messages", [])
            if not msgs:
                raise ValueError("分岐元のメッセージがありません。")

            target_idx: int | None = None
            if message_id:
                for i, m in enumerate(msgs):
                    if m.get("id") == message_id and m.get("role") == "assistant":
                        target_idx = i
                        break
            else:
                for i in range(len(msgs) - 1, -1, -1):
                    if msgs[i].get("role") == "assistant":
                        target_idx = i
                        break

            if target_idx is None:
                raise KeyError("分岐対象のアシスタントメッセージが見つかりません。")
            if target_idx == 0 or msgs[target_idx - 1].get("role") != "user":
                raise ValueError("分岐元のユーザープロンプトが見つかりません。")

            target_msg = msgs[target_idx]
            user_msg = msgs[target_idx - 1]
            token_probs = target_msg.get("token_probs")
            if not isinstance(token_probs, list) or not (0 <= token_index < len(token_probs)):
                raise ValueError(f"token_index ({token_index}) が範囲外です。")

            prefix_probs = [dict(tp) for tp in token_probs[:token_index]]
            prefix_ids = [int(tp["token_id"]) for tp in prefix_probs]
            prefix_ids.append(int(new_token_id))

            orig_entry = token_probs[token_index]
            chosen_prob = 1.0
            chosen_str = ""
            top5 = orig_entry.get("top5", [])
            if isinstance(top5, list):
                for cand in top5:
                    if isinstance(cand, dict) and int(cand.get("token_id", -1)) == int(new_token_id):
                        chosen_prob = float(cand.get("prob", 1.0))
                        chosen_str = str(cand.get("token_str", ""))
                        break

            branched_entry: dict[str, Any] = {
                "index": token_index,
                "token_id": int(new_token_id),
                "text": "",
                "prob": round(chosen_prob, 5),
                "top5": top5,
                "branched": True,
            }
            if chosen_str:
                branched_entry["token_str"] = chosen_str
            prefix_probs.append(branched_entry)

            user_text = str(user_msg.get("content", ""))
            user_mode = str(user_msg.get("mode") or target_msg.get("mode") or "chat")
            user_one_shot = bool(user_msg.get("one_shot", False))

            pairs: list[tuple[str, str]] = []
            pending_user: str | None = None
            for msg in msgs[: target_idx - 1]:
                role = msg.get("role")
                content = str(msg.get("content", ""))
                if role == "user":
                    pending_user = content
                elif role == "assistant" and pending_user is not None:
                    pairs.append((pending_user, content))
                    pending_user = None

            del msgs[target_idx:]
            conv["updated_at"] = _utc_now_iso()
            self._save()
            return user_text, pairs, user_mode, user_one_shot, prefix_ids, prefix_probs


class SelectModelRequest(BaseModel):
    model_id: str | None = None
    path: str | None = None


class CreateConversationRequest(BaseModel):
    title: str | None = None


class ChatStreamRequest(BaseModel):
    conversation_id: str | None = None
    message: str = ""
    mode: Literal["chat", "completion"] = "chat"
    one_shot: bool = False
    regenerate: bool = False
    temperature: float = Field(default=0.7, ge=0.0, le=3.0)
    top_k: int = Field(default=40, ge=0, le=500)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    max_new_tokens: int = Field(default=256, ge=1, le=2048)
    repetition_penalty: float = Field(default=1.1, gt=0.0, le=3.0)
    max_history_turns: int = Field(default=6, ge=0, le=50)
    seed: int | None = None
    prefix_token_ids: list[int] | None = None
    request_id: str | None = None


class ChatBranchRequest(BaseModel):
    conversation_id: str
    message_id: str | None = None
    token_index: int = Field(ge=0)
    new_token_id: int = Field(ge=0)
    mode: Literal["chat", "completion"] | None = None
    one_shot: bool | None = None
    temperature: float = Field(default=0.7, ge=0.0, le=3.0)
    top_k: int = Field(default=40, ge=0, le=500)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    max_new_tokens: int = Field(default=256, ge=1, le=2048)
    repetition_penalty: float = Field(default=1.1, gt=0.0, le=3.0)
    max_history_turns: int = Field(default=6, ge=0, le=50)
    seed: int | None = None
    request_id: str | None = None


class ArenaStreamRequest(BaseModel):
    left_model_id: str
    right_model_id: str
    message: str
    mode: Literal["chat", "completion"] = "chat"
    one_shot: bool = True
    left_history: list[list[str]] = Field(default_factory=list)
    right_history: list[list[str]] = Field(default_factory=list)
    temperature: float = Field(default=0.7, ge=0.0, le=3.0)
    top_k: int = Field(default=40, ge=0, le=500)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    max_new_tokens: int = Field(default=256, ge=1, le=2048)
    repetition_penalty: float = Field(default=1.1, gt=0.0, le=3.0)
    max_history_turns: int = Field(default=6, ge=0, le=50)
    seed: int | None = None
    left_prefix_token_ids: list[int] | None = None
    right_prefix_token_ids: list[int] | None = None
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

    def _normalize_history_pairs(raw: list[list[str]], max_turns: int) -> list[tuple[str, str]]:
        pairs: list[tuple[str, str]] = []
        for entry in raw:
            if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                pairs.append((str(entry[0]), str(entry[1])))
        if max_turns > 0 and len(pairs) > max_turns:
            pairs = pairs[-max_turns:]
        return pairs

    def _stream_single_sse_response(
        *,
        request: Request,
        model: SmallLM,
        tokenizer: Any,
        active_info: dict[str, Any],
        conv_id: str,
        user_text: str,
        effective_history: list[tuple[str, str]],
        mode: str,
        one_shot: bool,
        temperature: float,
        top_k: int,
        top_p: float,
        max_new_tokens: int,
        repetition_penalty: float,
        seed: int | None,
        prefix_token_ids: list[int] | None = None,
        prefix_token_probs: list[dict[str, Any]] | None = None,
        request_id: str | None = None,
    ) -> StreamingResponse:
        history_turns_used = len(effective_history)
        req_id = (request_id or "").strip() or uuid.uuid4().hex[:12]
        stop_event = manager.register_stop_event(req_id)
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
                    stream_kwargs: dict[str, Any] = {
                        "history": effective_history,
                        "mode": mode,
                        "max_new_tokens": max_new_tokens,
                        "temperature": temperature,
                        "top_k": top_k if top_k > 0 else None,
                        "top_p": top_p if 0.0 < top_p < 1.0 else None,
                        "repetition_penalty": repetition_penalty,
                        "seed": seed,
                        "prefix_token_ids": prefix_token_ids,
                        "prefix_token_probs": prefix_token_probs,
                        "device": manager.device,
                        "amp_dtype": manager.amp_dtype,
                        "use_amp": manager.use_amp,
                        "stop_event": stop_event,
                    }
                    for item in stream_reply_tokens(
                        model,
                        tokenizer,
                        user_text,
                        **stream_kwargs,
                    ):
                        if item["type"] == "token":
                            tok_event: dict[str, Any] = {
                                "text": item.get("text", ""),
                                "request_id": req_id,
                            }
                            if item.get("token_info") is not None:
                                tok_event["token_info"] = item["token_info"]
                            _push("token", tok_event)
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
                            one_shot=one_shot,
                            history_turns_used=history_turns_used,
                            mode=mode,
                            seed=seed,
                            token_probs=done_payload.get("token_probs"),
                            moe_stats=done_payload.get("moe_stats"),
                        )
                        _push(
                            "done",
                            {
                                "request_id": req_id,
                                "conversation_id": conv_id,
                                "message_id": saved["id"],
                                "title": conv_title,
                                "content": done_payload["content"],
                                "tokens": done_payload["tokens"],
                                "elapsed_sec": done_payload["elapsed_sec"],
                                "tokens_per_sec": done_payload["tokens_per_sec"],
                                "stopped": done_payload["stopped"],
                                "one_shot": one_shot,
                                "mode": mode,
                                "seed": seed,
                                "history_turns_used": history_turns_used,
                                "model_name": active_info.get("name"),
                                "token_probs": done_payload.get("token_probs"),
                                "moe_stats": done_payload.get("moe_stats"),
                            },
                        )
                except Exception as exc:
                    _push("error", {"request_id": req_id, "message": str(exc)})
                finally:
                    manager.unregister_stop_event(req_id)
                    loop.call_soon_threadsafe(queue.put_nowait, None)

            worker = threading.Thread(target=_worker, name=f"web-chat-{req_id}", daemon=True)
            yield _format_sse(
                "start",
                {
                    "request_id": req_id,
                    "conversation_id": conv_id,
                    "title": conv_title,
                    "one_shot": one_shot,
                    "mode": mode,
                    "seed": seed,
                    "history_turns_used": history_turns_used,
                    "model_name": active_info.get("name"),
                    "model_badge": active_info.get("badge"),
                    "use_moe": bool(active_info.get("use_moe", False)),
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
                manager.unregister_stop_event(req_id)

        return StreamingResponse(
            _event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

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
            user_text = req.message.strip() if req.mode == "chat" else req.message
            if not user_text.strip():
                raise HTTPException(status_code=400, detail="メッセージを入力してください。")
            conv = store.ensure_conversation(req.conversation_id)
            conv_id = str(conv["id"])
            prior_pairs = store.get_history_pairs(conv_id, max_turns=req.max_history_turns)
            store.append_user_message(conv_id, user_text, one_shot=req.one_shot, mode=req.mode)

        effective_history = [] if (req.one_shot or req.mode == "completion") else prior_pairs
        if req.max_history_turns > 0 and len(effective_history) > req.max_history_turns:
            effective_history = effective_history[-req.max_history_turns :]

        return _stream_single_sse_response(
            request=request,
            model=model,
            tokenizer=tokenizer,
            active_info=active_info,
            conv_id=conv_id,
            user_text=user_text,
            effective_history=effective_history,
            mode=req.mode,
            one_shot=req.one_shot,
            temperature=req.temperature,
            top_k=req.top_k,
            top_p=req.top_p,
            max_new_tokens=req.max_new_tokens,
            repetition_penalty=req.repetition_penalty,
            seed=req.seed,
            prefix_token_ids=req.prefix_token_ids,
            request_id=req.request_id,
        )

    @app.post("/api/chat/branch")
    async def chat_branch(req: ChatBranchRequest, request: Request) -> StreamingResponse:
        try:
            model, tokenizer, active_info = manager.get_snapshot()
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        try:
            (
                user_text,
                prior_pairs,
                user_mode,
                user_one_shot,
                prefix_ids,
                prefix_probs,
            ) = store.prepare_branch(
                req.conversation_id,
                req.message_id,
                req.token_index,
                req.new_token_id,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        resolved_mode = req.mode or ("completion" if user_mode == "completion" else "chat")
        resolved_one_shot = user_one_shot if req.one_shot is None else bool(req.one_shot)
        effective_history = [] if (resolved_one_shot or resolved_mode == "completion") else prior_pairs
        if req.max_history_turns > 0 and len(effective_history) > req.max_history_turns:
            effective_history = effective_history[-req.max_history_turns :]

        return _stream_single_sse_response(
            request=request,
            model=model,
            tokenizer=tokenizer,
            active_info=active_info,
            conv_id=req.conversation_id,
            user_text=user_text,
            effective_history=effective_history,
            mode=resolved_mode,
            one_shot=resolved_one_shot,
            temperature=req.temperature,
            top_k=req.top_k,
            top_p=req.top_p,
            max_new_tokens=req.max_new_tokens,
            repetition_penalty=req.repetition_penalty,
            seed=req.seed,
            prefix_token_ids=prefix_ids,
            prefix_token_probs=prefix_probs,
            request_id=req.request_id,
        )

    @app.post("/api/arena/stream")
    async def arena_stream(req: ArenaStreamRequest, request: Request) -> StreamingResponse:
        user_text = req.message.strip() if req.mode == "chat" else req.message
        if not user_text.strip():
            raise HTTPException(status_code=400, detail="メッセージを入力してください。")

        try:
            execution_mode, bundles = await asyncio.to_thread(
                manager.prepare_arena_pair,
                req.left_model_id,
                req.right_model_id,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"アリーナモデルの読み込みに失敗しました: {exc}") from exc

        req_id = (req.request_id or "").strip() or uuid.uuid4().hex[:12]
        stop_event = manager.register_stop_event(req_id)

        left_hist = (
            []
            if (req.one_shot or req.mode == "completion")
            else _normalize_history_pairs(req.left_history, req.max_history_turns)
        )
        right_hist = (
            []
            if (req.one_shot or req.mode == "completion")
            else _normalize_history_pairs(req.right_history, req.max_history_turns)
        )

        async def _arena_generator() -> AsyncIterator[str]:
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()

            def _push(event_name: str, payload: dict[str, Any]) -> None:
                loop.call_soon_threadsafe(queue.put_nowait, (event_name, payload))

            def _run_side(
                side: str,
                model: SmallLM,
                tokenizer: Any,
                info: dict[str, Any],
                history: list[tuple[str, str]],
                prefix_ids: list[int] | None,
            ) -> None:
                try:
                    _push(
                        "side_start",
                        {
                            "side": side,
                            "request_id": req_id,
                            "model_id": info.get("id"),
                            "model_name": info.get("name"),
                            "model_badge": info.get("badge"),
                            "use_moe": bool(info.get("use_moe", False)),
                        },
                    )
                    done_payload: dict[str, Any] | None = None
                    for item in stream_reply_tokens(
                        model,
                        tokenizer,
                        user_text,
                        history=history,
                        mode=req.mode,
                        max_new_tokens=req.max_new_tokens,
                        temperature=req.temperature,
                        top_k=req.top_k if req.top_k > 0 else None,
                        top_p=req.top_p if 0.0 < req.top_p < 1.0 else None,
                        repetition_penalty=req.repetition_penalty,
                        seed=req.seed,
                        prefix_token_ids=prefix_ids,
                        device=manager.device,
                        amp_dtype=manager.amp_dtype,
                        use_amp=manager.use_amp,
                        stop_event=stop_event,
                    ):
                        if item["type"] == "token":
                            tok_event: dict[str, Any] = {
                                "side": side,
                                "text": item.get("text", ""),
                                "request_id": req_id,
                            }
                            if item.get("token_info") is not None:
                                tok_event["token_info"] = item["token_info"]
                            _push("token", tok_event)
                        elif item["type"] == "done":
                            done_payload = item

                    if done_payload is not None:
                        _push(
                            "side_done",
                            {
                                "side": side,
                                "request_id": req_id,
                                "model_id": info.get("id"),
                                "model_name": info.get("name"),
                                "model_badge": info.get("badge"),
                                "use_moe": bool(info.get("use_moe", False)),
                                "content": done_payload["content"],
                                "tokens": done_payload["tokens"],
                                "elapsed_sec": done_payload["elapsed_sec"],
                                "tokens_per_sec": done_payload["tokens_per_sec"],
                                "stopped": done_payload["stopped"],
                                "mode": req.mode,
                                "seed": req.seed,
                                "token_probs": done_payload.get("token_probs"),
                                "moe_stats": done_payload.get("moe_stats"),
                            },
                        )
                except Exception as exc:
                    _push("side_error", {"side": side, "request_id": req_id, "message": str(exc)})

            def _coordinator() -> None:
                try:
                    if execution_mode == "concurrent" and bundles is not None:
                        lm, ltok, linfo = bundles["left"]
                        rm, rtok, rinfo = bundles["right"]
                        t_left = threading.Thread(
                            target=_run_side,
                            args=("left", lm, ltok, linfo, left_hist, req.left_prefix_token_ids),
                            daemon=True,
                        )
                        t_right = threading.Thread(
                            target=_run_side,
                            args=("right", rm, rtok, rinfo, right_hist, req.right_prefix_token_ids),
                            daemon=True,
                        )
                        t_left.start()
                        t_right.start()
                        t_left.join()
                        t_right.join()
                    else:
                        for side, mid, hist, pref in (
                            ("left", req.left_model_id, left_hist, req.left_prefix_token_ids),
                            ("right", req.right_model_id, right_hist, req.right_prefix_token_ids),
                        ):
                            if stop_event.is_set():
                                break
                            sm, stok, sinfo = None, None, None
                            try:
                                sm, stok, sinfo = manager.load_model_standalone(mid)
                                _run_side(side, sm, stok, sinfo, hist, pref)
                            except Exception as exc:
                                _push("side_error", {"side": side, "request_id": req_id, "message": str(exc)})
                            finally:
                                del sm, stok, sinfo
                                manager._clear_cuda_cache()

                    _push(
                        "arena_done",
                        {
                            "request_id": req_id,
                            "execution_mode": execution_mode,
                            "stopped": stop_event.is_set(),
                        },
                    )
                finally:
                    manager.unregister_stop_event(req_id)
                    loop.call_soon_threadsafe(queue.put_nowait, None)

            start_payload: dict[str, Any] = {
                "request_id": req_id,
                "execution_mode": execution_mode,
                "left_model_id": req.left_model_id,
                "right_model_id": req.right_model_id,
                "mode": req.mode,
                "one_shot": req.one_shot,
                "seed": req.seed,
            }
            if bundles is not None:
                start_payload["left_model_badge"] = bundles["left"][2].get("badge")
                start_payload["right_model_badge"] = bundles["right"][2].get("badge")
            yield _format_sse("arena_start", start_payload)

            worker = threading.Thread(target=_coordinator, name=f"arena-{req_id}", daemon=True)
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
                worker.join(timeout=10.0)
                manager.unregister_stop_event(req_id)

        return StreamingResponse(
            _arena_generator(),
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
