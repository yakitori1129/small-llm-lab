from __future__ import annotations

import argparse
import inspect
import json
import random
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config import load_yaml_config


def select_token_dtype(vocab_size: int) -> str:
    """Select compact unsigned integer dtype based on vocabulary size."""
    if vocab_size <= 0:
        raise ValueError(f"vocab_size must be positive, got {vocab_size}")
    return "uint16" if vocab_size <= 65535 else "uint32"


def _get_vocab_size(tokenizer: Any) -> int:
    base_vocab = getattr(tokenizer, "vocab_size", None)
    try:
        length_vocab = len(tokenizer)
    except TypeError:
        length_vocab = None

    if base_vocab is not None and length_vocab is not None:
        return max(int(base_vocab), int(length_vocab))
    if length_vocab is not None:
        return int(length_vocab)
    if base_vocab is not None:
        return int(base_vocab)
    raise ValueError("Tokenizer must expose vocab_size or __len__")


def _build_encode_fn(tokenizer: Any):
    encode_fn = tokenizer.encode
    try:
        sig = inspect.signature(encode_fn)
        supports_add_special = "add_special_tokens" in sig.parameters
    except (TypeError, ValueError):
        supports_add_special = False

    if supports_add_special:
        return lambda text: encode_fn(text, add_special_tokens=False)
    return lambda text: encode_fn(text)


def _flush_buffer(buf: list[int], file_handle: Any, np_dtype: np.dtype) -> int:
    if not buf:
        return 0
    arr = np.asarray(buf, dtype=np_dtype)
    arr.tofile(file_handle)
    count = len(buf)
    buf.clear()
    return count


def _iter_encoded_docs(
    text_iter: Iterable[str],
    tokenizer: Any,
    encode_single: Any,
    add_eos: bool,
    eos_token_id: int | None,
    batch_size: int,
) -> Iterable[list[int]]:
    use_fast_batch = bool(getattr(tokenizer, "is_fast", False)) and callable(tokenizer)
    if not use_fast_batch:
        for text in text_iter:
            if not isinstance(text, str) or not text:
                continue
            ids = [int(t) for t in encode_single(text)]
            if add_eos and eos_token_id is not None:
                ids.append(int(eos_token_id))
            if ids:
                yield ids
        return

    batch: list[str] = []
    for text in text_iter:
        if not isinstance(text, str) or not text:
            continue
        batch.append(text)
        if len(batch) >= batch_size:
            encoded = tokenizer(
                batch,
                add_special_tokens=False,
                truncation=False,
                return_attention_mask=False,
                return_token_type_ids=False,
            )["input_ids"]
            batch.clear()
            for doc_ids in encoded:
                ids = [int(t) for t in doc_ids]
                if add_eos and eos_token_id is not None:
                    ids.append(int(eos_token_id))
                if ids:
                    yield ids
    if batch:
        encoded = tokenizer(
            batch,
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )["input_ids"]
        for doc_ids in encoded:
            ids = [int(t) for t in doc_ids]
            if add_eos and eos_token_id is not None:
                ids.append(int(eos_token_id))
            if ids:
                yield ids


def prepare_tokens_from_iterator(
    text_iter: Iterable[str],
    tokenizer: Any,
    output_dir: str | Path,
    val_ratio: float = 0.01,
    max_tokens: int | None = None,
    seed: int = 42,
    chunk_size: int = 65536,
    add_eos: bool = True,
    val_text_iter: Iterable[str] | None = None,
    dataset_name: str | None = None,
    dataset_config: str | None = None,
    text_field: str = "text",
    tokenizer_name: str | None = None,
    show_progress: bool = False,
    batch_size: int = 128,
) -> dict[str, Any]:
    """Stream texts through a tokenizer directly into train.bin/val.bin and meta.json."""
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in [0.0, 1.0), got {val_ratio}")
    if max_tokens is not None and max_tokens <= 0:
        raise ValueError(f"max_tokens must be positive when set, got {max_tokens}")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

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

    train_buf: list[int] = []
    val_buf: list[int] = []
    train_tokens = 0
    val_tokens = 0
    total_tokens = 0

    pbar = tqdm(
        total=max_tokens,
        unit="tok",
        desc="Tokenizing",
        disable=not show_progress,
    )

    try:
        with train_bin_path.open("wb") as train_f, val_bin_path.open("wb") as val_f:
            if val_text_iter is None:
                for ids in _iter_encoded_docs(
                    text_iter,
                    tokenizer,
                    encode,
                    add_eos,
                    eos_token_id,
                    batch_size,
                ):
                    if max_tokens is not None:
                        remaining = max_tokens - total_tokens
                        if remaining <= 0:
                            break
                        if len(ids) > remaining:
                            ids = ids[:remaining]

                    total_tokens += len(ids)
                    pbar.update(len(ids))

                    if val_ratio > 0.0 and rng.random() < val_ratio:
                        val_buf.extend(ids)
                        if len(val_buf) >= chunk_size:
                            val_tokens += _flush_buffer(val_buf, val_f, np_dtype)
                    else:
                        train_buf.extend(ids)
                        if len(train_buf) >= chunk_size:
                            train_tokens += _flush_buffer(train_buf, train_f, np_dtype)

                    if max_tokens is not None and total_tokens >= max_tokens:
                        break
            else:
                if max_tokens is not None and val_ratio > 0.0:
                    val_limit: int | None = max(1, int(max_tokens * val_ratio))
                    train_limit: int | None = max(1, max_tokens - val_limit)
                elif max_tokens is not None:
                    train_limit = max_tokens
                    val_limit = 0
                else:
                    train_limit = None
                    val_limit = None

                train_collected = 0
                for ids in _iter_encoded_docs(
                    text_iter,
                    tokenizer,
                    encode,
                    add_eos,
                    eos_token_id,
                    batch_size,
                ):
                    if train_limit is not None:
                        remaining = train_limit - train_collected
                        if remaining <= 0:
                            break
                        if len(ids) > remaining:
                            ids = ids[:remaining]
                    train_collected += len(ids)
                    pbar.update(len(ids))
                    train_buf.extend(ids)
                    if len(train_buf) >= chunk_size:
                        train_tokens += _flush_buffer(train_buf, train_f, np_dtype)
                    if train_limit is not None and train_collected >= train_limit:
                        break

                val_collected = 0
                for ids in _iter_encoded_docs(
                    val_text_iter,
                    tokenizer,
                    encode,
                    add_eos,
                    eos_token_id,
                    batch_size,
                ):
                    if val_limit == 0:
                        break
                    if val_limit is not None:
                        remaining = val_limit - val_collected
                        if remaining <= 0:
                            break
                        if len(ids) > remaining:
                            ids = ids[:remaining]
                    val_collected += len(ids)
                    pbar.update(len(ids))
                    val_buf.extend(ids)
                    if len(val_buf) >= chunk_size:
                        val_tokens += _flush_buffer(val_buf, val_f, np_dtype)
                    if val_limit is not None and val_collected >= val_limit:
                        break

            train_tokens += _flush_buffer(train_buf, train_f, np_dtype)
            val_tokens += _flush_buffer(val_buf, val_f, np_dtype)
    finally:
        pbar.close()

    if val_text_iter is None and val_ratio > 0.0 and val_tokens == 0 and train_tokens >= 2:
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

    resolved_tokenizer_name = tokenizer_name or getattr(tokenizer, "name_or_path", None)
    meta: dict[str, Any] = {
        "dataset": dataset_name,
        "dataset_config": dataset_config,
        "text_field": text_field,
        "tokenizer_name": resolved_tokenizer_name,
        "vocab_size": vocab_size,
        "eos_token_id": int(eos_token_id) if eos_token_id is not None else None,
        "dtype": dtype_str,
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
    }
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    return meta


def _iter_hf_texts(dataset_iterable: Iterable[dict[str, Any]], text_field: str) -> Iterable[str]:
    for row in dataset_iterable:
        text = row.get(text_field)
        if isinstance(text, str) and text:
            yield text


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stream a Hugging Face dataset into uint16/uint32 memmap binary files."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional YAML config file (reads defaults from its 'data' section).",
    )
    parser.add_argument("--dataset", type=str, default=None, help="HF dataset name.")
    parser.add_argument(
        "--dataset-config",
        type=str,
        default=None,
        help="Optional HF dataset config/subset name.",
    )
    parser.add_argument("--split", type=str, default=None, help="Training split name.")
    parser.add_argument(
        "--val-split",
        type=str,
        default=None,
        help="Optional separate HF validation split name.",
    )
    parser.add_argument("--text-field", type=str, default=None, help="Text column name.")
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        help="Hugging Face tokenizer name or local path.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to write train.bin, val.bin, and meta.json.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Optional cap on total tokens for quick local testing.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=None,
        help="Fraction of documents/tokens routed to validation.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=65536,
        help="Token buffer size before flushing to disk.",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Pass trust_remote_code=True to Hugging Face loaders.",
    )
    parser.add_argument(
        "--no-eos",
        action="store_true",
        help="Do not append eos_token_id after each document.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    data_cfg: dict[str, Any] = {}
    seed = args.seed
    if args.config is not None:
        full_cfg = load_yaml_config(args.config)
        data_cfg = dict(full_cfg.get("data", {}))
        if "seed" in full_cfg and args.seed == 42:
            seed = int(full_cfg["seed"])

    dataset_name = args.dataset or data_cfg.get("dataset") or "roneneldan/TinyStories"
    dataset_config = (
        args.dataset_config
        if args.dataset_config is not None
        else data_cfg.get("dataset_config")
    )
    split = args.split or data_cfg.get("split") or "train"
    val_split = (
        args.val_split if args.val_split is not None else data_cfg.get("val_split")
    )
    text_field = args.text_field or data_cfg.get("text_field") or "text"
    tokenizer_name = args.tokenizer or data_cfg.get("tokenizer_name") or "gpt2"
    output_dir = args.output_dir or data_cfg.get("data_dir") or "data/tinystories"
    val_ratio = (
        args.val_ratio
        if args.val_ratio is not None
        else float(data_cfg.get("val_ratio", 0.01))
    )
    max_tokens = (
        args.max_tokens if args.max_tokens is not None else data_cfg.get("max_tokens")
    )
    if max_tokens is not None:
        max_tokens = int(max_tokens)

    from datasets import load_dataset
    from transformers import AutoTokenizer

    print(
        f"[prepare_data] dataset={dataset_name} (config={dataset_config}, split={split}), "
        f"tokenizer={tokenizer_name}, output_dir={output_dir}, max_tokens={max_tokens}"
    )

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name,
        trust_remote_code=args.trust_remote_code,
    )

    ds_kwargs: dict[str, Any] = {"split": split, "streaming": True}
    if args.trust_remote_code:
        ds_kwargs["trust_remote_code"] = True
    train_ds = load_dataset(dataset_name, name=dataset_config, **ds_kwargs)

    val_iter = None
    if val_split:
        val_kwargs = dict(ds_kwargs)
        val_kwargs["split"] = val_split
        val_ds = load_dataset(dataset_name, name=dataset_config, **val_kwargs)
        val_iter = _iter_hf_texts(val_ds, text_field)

    meta = prepare_tokens_from_iterator(
        text_iter=_iter_hf_texts(train_ds, text_field),
        tokenizer=tokenizer,
        output_dir=output_dir,
        val_ratio=val_ratio,
        max_tokens=max_tokens,
        seed=seed,
        chunk_size=args.chunk_size,
        add_eos=not args.no_eos,
        val_text_iter=val_iter,
        dataset_name=dataset_name,
        dataset_config=dataset_config,
        text_field=text_field,
        tokenizer_name=tokenizer_name,
        show_progress=True,
    )
    print(
        f"[prepare_data] Done -> train_tokens={meta['train_tokens']:,}, "
        f"val_tokens={meta['val_tokens']:,}, dtype={meta['dtype']}, "
        f"vocab_size={meta['vocab_size']}"
    )


if __name__ == "__main__":
    main()
