from __future__ import annotations

import argparse
import inspect
import json
import random
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.chat_format import (
    ASSISTANT_TOKEN,
    EOS_TOKEN,
    USER_TOKEN,
    _resolve_token_id,
    format_user_message,
)
from src.hf_sync import upload_token_dataset_to_hf
from src.prepare_data import (
    _build_encode_fn,
    _flush_buffer,
    _get_vocab_size,
    select_token_dtype,
)


@dataclass
class MixSource:
    """Weighted text stream source for annealing data mixture."""

    name: str
    ratio: float
    iter_factory: Callable[[], Iterable[str]]
    dataset_name: str | None = None
    repeat: bool = True


def _tokenizer_has_chat_tokens(tokenizer: Any) -> bool:
    return (
        _resolve_token_id(tokenizer, USER_TOKEN, required=False) is not None
        and _resolve_token_id(tokenizer, ASSISTANT_TOKEN, required=False) is not None
    )


def format_dialogue_record(
    record: dict[str, Any],
    use_chat_tokens: bool = True,
) -> str | None:
    """Format a dialogue/SFT dataset row (e.g. Magpie conversations or Dolly format) into text."""
    conv = record.get("conversations")
    if conv is None:
        conv = record.get("messages")

    turns: list[tuple[str, str]] = []
    if isinstance(conv, list):
        pending_user: str | None = None
        for msg in conv:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or msg.get("from") or "").strip().lower()
            content = msg.get("content")
            if content is None:
                content = msg.get("value")
            if not isinstance(content, str):
                continue
            text = content.strip()
            if not text:
                continue
            if role in ("user", "human"):
                pending_user = text
            elif role in ("assistant", "gpt", "model", "bot"):
                if pending_user is not None:
                    turns.append((pending_user, text))
                    pending_user = None
    else:
        inst = record.get("instruction")
        inp = record.get("input")
        out = record.get("output")
        if isinstance(inst, str) and inst.strip() and isinstance(out, str) and out.strip():
            user_msg = format_user_message(inst, inp if isinstance(inp, str) else None)
            if user_msg:
                turns.append((user_msg, out.strip()))

    if turns:
        if use_chat_tokens:
            formatted_turns = [
                f"{USER_TOKEN}{user_text}{EOS_TOKEN}{ASSISTANT_TOKEN}{assistant_text}"
                for user_text, assistant_text in turns
            ]
            return EOS_TOKEN.join(formatted_turns)
        formatted_turns = [
            f"ユーザー: {user_text}\nアシスタント: {assistant_text}"
            for user_text, assistant_text in turns
        ]
        return "\n\n".join(formatted_turns)

    plain = record.get("text")
    if isinstance(plain, str) and plain.strip():
        return plain.strip()
    return None


def _coerce_mix_source(
    source: MixSource | tuple[str, float, Iterable[str] | Callable[[], Iterable[str]]],
) -> MixSource:
    if isinstance(source, MixSource):
        return source
    name, ratio, provider = source
    if callable(provider):
        return MixSource(name=str(name), ratio=float(ratio), iter_factory=provider)
    if isinstance(provider, Sequence):
        seq_ref = provider
        return MixSource(
            name=str(name),
            ratio=float(ratio),
            iter_factory=lambda s=seq_ref: iter(s),
            repeat=True,
        )
    iter_once = iter(provider)
    return MixSource(
        name=str(name),
        ratio=float(ratio),
        iter_factory=lambda it=iter_once: it,
        repeat=False,
    )


def _format_secs(seconds: float) -> str:
    if seconds < 0 or seconds == float("inf"):
        return "--:--:--"
    total = int(seconds)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def prepare_mixed_tokens(
    sources: Sequence[
        MixSource | tuple[str, float, Iterable[str] | Callable[[], Iterable[str]]]
    ],
    tokenizer: Any,
    output_dir: str | Path,
    max_tokens: int | None = 300_000_000,
    val_ratio: float = 0.005,
    seed: int = 42,
    chunk_size: int = 65536,
    add_eos: bool = True,
    tokenizer_name: str | None = None,
    show_progress: bool = False,
    log_interval_sec: float = 1.0,
) -> dict[str, Any]:
    """Stream and proportionally mix multiple text sources into train.bin, val.bin, and meta.json."""
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in [0.0, 1.0), got {val_ratio}")
    if max_tokens is not None and max_tokens <= 0:
        raise ValueError(f"max_tokens must be positive when set, got {max_tokens}")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    active_sources = [s for s in (_coerce_mix_source(src) for src in sources) if s.ratio > 0.0]
    if not active_sources:
        raise ValueError("At least one mixing source must have ratio > 0.")

    total_ratio = sum(s.ratio for s in active_sources)
    norm_ratios = [s.ratio / total_ratio for s in active_sources]

    target_tokens: list[int] | None = None
    if max_tokens is not None:
        raw_targets = [int(max_tokens * r) for r in norm_ratios]
        remainder = max_tokens - sum(raw_targets)
        if remainder > 0:
            order = sorted(
                range(len(active_sources)),
                key=lambda i: (max_tokens * norm_ratios[i]) - raw_targets[i],
                reverse=True,
            )
            for idx in order[:remainder]:
                raw_targets[idx] += 1
        target_tokens = raw_targets

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    train_bin_path = out_path / "train.bin"
    val_bin_path = out_path / "val.bin"
    meta_path = out_path / "meta.json"

    vocab_size = _get_vocab_size(tokenizer)
    dtype_str = select_token_dtype(vocab_size)
    np_dtype = np.dtype(dtype_str)
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    encode = _build_encode_fn(tokenizer)
    rng = random.Random(seed)

    n_src = len(active_sources)
    iterators = [iter(src.iter_factory()) for src in active_sources]
    tokens_collected = [0] * n_src
    docs_collected = [0] * n_src
    pass_docs = [0] * n_src
    passes = [1] * n_src
    exhausted = [False] * n_src

    train_buf: list[int] = []
    val_buf: list[int] = []
    train_tokens = 0
    val_tokens = 0
    total_tokens = 0

    interval_sec = max(0.0, float(log_interval_sec))
    start_time = time.monotonic()
    last_log_time = start_time
    last_logged_tokens = 0

    def _emit_progress(force: bool = False) -> None:
        nonlocal last_log_time, last_logged_tokens
        if not show_progress:
            return
        now = time.monotonic()
        if not force:
            if interval_sec <= 0.0 or (now - last_log_time) < interval_sec:
                return
        elif total_tokens == last_logged_tokens and total_tokens > 0:
            return
        elapsed = max(1e-6, now - start_time)
        tok_s = total_tokens / elapsed
        if max_tokens is not None and max_tokens > 0:
            pct = 100.0 * total_tokens / float(max_tokens)
            eta_s = max(0.0, (max_tokens - total_tokens) / max(1.0, tok_s))
            print(
                f"[prepare_anneal_data] {total_tokens:,}/{max_tokens:,} tok ({pct:5.1f}%) | "
                f"{tok_s:,.0f} tok/s | elapsed {_format_secs(elapsed)} | eta {_format_secs(eta_s)}",
                flush=True,
            )
        else:
            print(
                f"[prepare_anneal_data] {total_tokens:,} tok | {tok_s:,.0f} tok/s | "
                f"elapsed {_format_secs(elapsed)}",
                flush=True,
            )
        last_log_time = now
        last_logged_tokens = total_tokens

    with train_bin_path.open("wb") as train_f, val_bin_path.open("wb") as val_f:
        while max_tokens is None or total_tokens < max_tokens:
            if target_tokens is not None:
                eligible = [
                    i
                    for i in range(n_src)
                    if not exhausted[i] and tokens_collected[i] < target_tokens[i]
                ]
                in_fallback = False
                if not eligible:
                    eligible = [i for i in range(n_src) if not exhausted[i]]
                    in_fallback = True
            else:
                eligible = [i for i in range(n_src) if not exhausted[i]]
                in_fallback = False

            if not eligible:
                break

            deficits = [
                norm_ratios[i] * (total_tokens + 1024) - tokens_collected[i]
                for i in eligible
            ]
            if any(d > 0.0 for d in deficits):
                weights = [max(d, 1e-3) for d in deficits]
            else:
                weights = [norm_ratios[i] for i in eligible]

            src_idx = rng.choices(eligible, weights=weights, k=1)[0]

            text: str | None = None
            while text is None:
                try:
                    candidate = next(iterators[src_idx])
                except StopIteration:
                    if active_sources[src_idx].repeat and pass_docs[src_idx] > 0:
                        passes[src_idx] += 1
                        pass_docs[src_idx] = 0
                        iterators[src_idx] = iter(active_sources[src_idx].iter_factory())
                        continue
                    exhausted[src_idx] = True
                    break
                if isinstance(candidate, str) and candidate.strip():
                    text = candidate
                    pass_docs[src_idx] += 1

            if text is None:
                continue

            ids = [int(t) for t in encode(text)]
            if add_eos and eos_token_id is not None:
                ids.append(int(eos_token_id))
            if not ids:
                continue

            if max_tokens is not None:
                global_remaining = max_tokens - total_tokens
                if global_remaining <= 0:
                    break
                limit = global_remaining
                if (
                    not in_fallback
                    and target_tokens is not None
                    and tokens_collected[src_idx] < target_tokens[src_idx]
                ):
                    source_remaining = target_tokens[src_idx] - tokens_collected[src_idx]
                    limit = min(global_remaining, source_remaining)
                if limit <= 0:
                    continue
                if len(ids) > limit:
                    ids = ids[:limit]

            n_toks = len(ids)
            total_tokens += n_toks
            tokens_collected[src_idx] += n_toks
            docs_collected[src_idx] += 1
            _emit_progress(force=False)

            if val_ratio > 0.0 and rng.random() < val_ratio:
                val_buf.extend(ids)
                if len(val_buf) >= chunk_size:
                    val_tokens += _flush_buffer(val_buf, val_f, np_dtype)
            else:
                train_buf.extend(ids)
                if len(train_buf) >= chunk_size:
                    train_tokens += _flush_buffer(train_buf, train_f, np_dtype)

        train_tokens += _flush_buffer(train_buf, train_f, np_dtype)
        val_tokens += _flush_buffer(val_buf, val_f, np_dtype)
        _emit_progress(force=True)

    if val_ratio > 0.0 and val_tokens == 0 and train_tokens >= 2:
        carve = min(train_tokens - 1, max(1, int(train_tokens * val_ratio)))
        itemsize = np_dtype.itemsize
        byte_offset = (train_tokens - carve) * itemsize
        with train_bin_path.open("r+b") as train_f:
            train_f.seek(byte_offset)
            tail_bytes = train_f.read(carve * itemsize)
            train_f.truncate(byte_offset)
        with val_bin_path.open("wb") as val_f:
            val_f.write(tail_bytes)
        train_tokens -= carve
        val_tokens = carve

    actual_total = train_tokens + val_tokens
    mixture_summary = {}
    for i, src in enumerate(active_sources):
        mixture_summary[src.name] = {
            "dataset": src.dataset_name or src.name,
            "target_ratio": round(norm_ratios[i], 6),
            "actual_ratio": round(
                (tokens_collected[i] / total_tokens) if total_tokens > 0 else 0.0,
                6,
            ),
            "tokens": tokens_collected[i],
            "docs": docs_collected[i],
            "passes": passes[i],
        }

    resolved_tokenizer_name = tokenizer_name or getattr(tokenizer, "name_or_path", None)
    meta: dict[str, Any] = {
        "dataset": "anneal_mixture",
        "tokenizer_name": resolved_tokenizer_name,
        "vocab_size": vocab_size,
        "eos_token_id": int(eos_token_id) if eos_token_id is not None else None,
        "dtype": dtype_str,
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "total_tokens": actual_total,
        "mixture": mixture_summary,
    }
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    return meta


def _make_hf_text_factory(
    dataset_name: str,
    dataset_config: str | None,
    split: str,
    seed: int,
    shuffle_buffer_size: int,
    extractor: Callable[[dict[str, Any]], str | None],
) -> Callable[[], Iterable[str]]:
    pass_counter = {"n": 0}

    def _factory() -> Iterable[str]:
        from datasets import load_dataset

        load_kwargs: dict[str, Any] = {"split": split, "streaming": True}
        if dataset_config:
            load_kwargs["name"] = dataset_config
        ds = load_dataset(dataset_name, **load_kwargs)
        if shuffle_buffer_size > 0:
            ds = ds.shuffle(seed=seed + pass_counter["n"], buffer_size=shuffle_buffer_size)
        pass_counter["n"] += 1
        for row in ds:
            text = extractor(row)
            if isinstance(text, str) and text:
                yield text

    return _factory


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stream, shuffle-mix, and tokenize high-quality Japanese corpora for annealing."
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        required=True,
        help="Path or HF ID of the pretrained 32k tokenizer.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/ja_100m_anneal",
        help="Output directory for train.bin, val.bin, and meta.json.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=300_000_000,
        help="Total target tokens across all mixed sources (default: 300,000,000).",
    )
    parser.add_argument("--val-ratio", type=float, default=0.005, help="Validation fraction.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--chunk-size", type=int, default=65536, help="Memmap write buffer size.")
    parser.add_argument(
        "--shuffle-buffer-size",
        type=int,
        default=1000,
        help="Streaming shuffle buffer size per source (0 disables streaming shuffle).",
    )

    parser.add_argument(
        "--general-dataset",
        type=str,
        default="KantaHayashiAI/ClimbMix-Ja",
        help="General replay HF dataset name.",
    )
    parser.add_argument("--general-config", type=str, default=None, help="General dataset config.")
    parser.add_argument("--general-split", type=str, default="train", help="General dataset split.")
    parser.add_argument("--general-text-field", type=str, default="text", help="General text column.")
    parser.add_argument("--general-ratio", type=float, default=0.4, help="Mixture weight for general data.")

    parser.add_argument(
        "--wiki-dataset",
        type=str,
        default="wikimedia/wikipedia",
        help="Wikipedia HF dataset name.",
    )
    parser.add_argument("--wiki-config", type=str, default="20231101.ja", help="Wikipedia config.")
    parser.add_argument("--wiki-split", type=str, default="train", help="Wikipedia split.")
    parser.add_argument("--wiki-text-field", type=str, default="text", help="Wikipedia text column.")
    parser.add_argument("--wiki-ratio", type=float, default=0.3, help="Mixture weight for Wikipedia.")

    parser.add_argument(
        "--dialogue-dataset",
        type=str,
        default="alfredplpl/japanese-magpie-sft-100k",
        help="High-quality dialogue/instruction HF dataset name.",
    )
    parser.add_argument("--dialogue-config", type=str, default=None, help="Dialogue dataset config.")
    parser.add_argument("--dialogue-split", type=str, default="train", help="Dialogue dataset split.")
    parser.add_argument("--dialogue-ratio", type=float, default=0.3, help="Mixture weight for dialogue.")
    parser.add_argument(
        "--dialogue-format",
        choices=["auto", "chat_tokens", "plain"],
        default="auto",
        help="How to format dialogue conversations into pretraining text.",
    )

    parser.add_argument(
        "--no-repeat-sources",
        action="store_true",
        help="Do not loop smaller datasets if they finish before reaching max_tokens.",
    )
    parser.add_argument(
        "--log-interval-sec",
        type=float,
        default=1.0,
        help="Minimum interval in seconds between progress log lines (default: 1.0).",
    )
    parser.add_argument(
        "--push-hf-dataset",
        type=str,
        default=None,
        help="Optional HF Dataset repo ID (e.g. user/ja-100m-moe-data) to upload generated files.",
    )
    parser.add_argument(
        "--split-chunk-mb",
        type=int,
        default=1000,
        help="Split train.bin into N MiB chunks when uploading to HF Dataset (default: 1000; <=0 disables).",
    )
    parser.add_argument(
        "--public-hf-dataset",
        action="store_true",
        help="Create HF Dataset repo as public instead of private when --push-hf-dataset is used.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable periodic progress logs.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    repeat_sources = not args.no_repeat_sources

    if args.dialogue_format == "chat_tokens":
        use_chat_tokens = True
    elif args.dialogue_format == "plain":
        use_chat_tokens = False
    else:
        use_chat_tokens = _tokenizer_has_chat_tokens(tokenizer)

    sources: list[MixSource] = []
    if args.general_ratio > 0:
        gen_field = str(args.general_text_field)
        sources.append(
            MixSource(
                name="general",
                ratio=args.general_ratio,
                dataset_name=args.general_dataset,
                repeat=repeat_sources,
                iter_factory=_make_hf_text_factory(
                    dataset_name=args.general_dataset,
                    dataset_config=args.general_config,
                    split=args.general_split,
                    seed=args.seed,
                    shuffle_buffer_size=args.shuffle_buffer_size,
                    extractor=lambda row, f=gen_field: row.get(f)
                    if isinstance(row.get(f), str)
                    else None,
                ),
            )
        )

    if args.wiki_ratio > 0:
        wiki_field = str(args.wiki_text_field)
        sources.append(
            MixSource(
                name="wikipedia",
                ratio=args.wiki_ratio,
                dataset_name=f"{args.wiki_dataset}:{args.wiki_config}",
                repeat=repeat_sources,
                iter_factory=_make_hf_text_factory(
                    dataset_name=args.wiki_dataset,
                    dataset_config=args.wiki_config,
                    split=args.wiki_split,
                    seed=args.seed + 1000,
                    shuffle_buffer_size=args.shuffle_buffer_size,
                    extractor=lambda row, f=wiki_field: row.get(f)
                    if isinstance(row.get(f), str)
                    else None,
                ),
            )
        )

    if args.dialogue_ratio > 0:
        sources.append(
            MixSource(
                name="dialogue",
                ratio=args.dialogue_ratio,
                dataset_name=args.dialogue_dataset,
                repeat=repeat_sources,
                iter_factory=_make_hf_text_factory(
                    dataset_name=args.dialogue_dataset,
                    dataset_config=args.dialogue_config,
                    split=args.dialogue_split,
                    seed=args.seed + 2000,
                    shuffle_buffer_size=args.shuffle_buffer_size,
                    extractor=lambda row, chat=use_chat_tokens: format_dialogue_record(
                        row, use_chat_tokens=chat
                    ),
                ),
            )
        )

    print(
        f"[prepare_anneal_data] tokenizer={args.tokenizer} | max_tokens={args.max_tokens:,} | "
        f"dialogue_chat_tokens={use_chat_tokens} | log_interval={args.log_interval_sec:.1f}s",
        flush=True,
    )
    meta = prepare_mixed_tokens(
        sources=sources,
        tokenizer=tokenizer,
        output_dir=args.output_dir,
        max_tokens=args.max_tokens,
        val_ratio=args.val_ratio,
        seed=args.seed,
        chunk_size=args.chunk_size,
        tokenizer_name=args.tokenizer,
        show_progress=not args.no_progress,
        log_interval_sec=args.log_interval_sec,
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False), flush=True)

    if args.push_hf_dataset:
        tok_dir = Path(args.tokenizer)
        split_bytes = int(args.split_chunk_mb) * 1024 * 1024 if args.split_chunk_mb > 0 else 0
        upload_token_dataset_to_hf(
            data_dir=args.output_dir,
            repo_id=args.push_hf_dataset,
            private=not args.public_hf_dataset,
            split_chunk_bytes=split_bytes,
            tokenizer_dir=tok_dir if tok_dir.is_dir() else None,
        )


if __name__ == "__main__":
    main()
