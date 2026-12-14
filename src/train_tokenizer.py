from __future__ import annotations

import argparse
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.chat_format import (
    ASSISTANT_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    PAD_TOKEN,
    SPECIAL_TOKENS,
    USER_TOKEN,
)
from src.config import load_yaml_config


def train_bpe_tokenizer(
    text_iter: Iterable[str],
    output_dir: str | Path,
    vocab_size: int = 32000,
    min_frequency: int = 2,
    max_docs: int | None = None,
    max_chars: int | None = None,
    batch_size: int = 1000,
    show_progress: bool = True,
) -> PreTrainedTokenizerFast:
    """Train a ByteLevel BPE Japanese tokenizer with chat special tokens."""
    min_vocab = len(SPECIAL_TOKENS) + 256
    if vocab_size < min_vocab:
        raise ValueError(
            f"vocab_size ({vocab_size}) must be at least {min_vocab} "
            f"(256 base byte tokens + {len(SPECIAL_TOKENS)} special tokens)."
        )
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    raw_tokenizer = Tokenizer(models.BPE())
    raw_tokenizer.normalizer = normalizers.NFC()
    raw_tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False,
        use_regex=True,
    )
    raw_tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=show_progress,
    )

    stats = {"docs": 0, "chars": 0}

    def _batch_iterator() -> Iterable[list[str]]:
        batch: list[str] = []
        for text in text_iter:
            if not isinstance(text, str) or not text:
                continue
            if max_docs is not None and stats["docs"] >= max_docs:
                break
            if max_chars is not None and stats["chars"] >= max_chars:
                break
            if max_chars is not None and stats["chars"] + len(text) > max_chars:
                remaining = max_chars - stats["chars"]
                if remaining <= 0:
                    break
                text = text[:remaining]

            batch.append(text)
            stats["docs"] += 1
            stats["chars"] += len(text)
            if len(batch) >= batch_size:
                yield batch
                batch = []
        if batch:
            yield batch

    raw_tokenizer.train_from_iterator(_batch_iterator(), trainer=trainer)

    if stats["docs"] == 0:
        raise RuntimeError("No non-empty documents were yielded to train the tokenizer.")

    fast_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw_tokenizer,
        bos_token=BOS_TOKEN,
        eos_token=EOS_TOKEN,
        pad_token=PAD_TOKEN,
        additional_special_tokens=[USER_TOKEN, ASSISTANT_TOKEN],
        model_max_length=100_000,
    )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    fast_tokenizer.save_pretrained(str(out_path))
    return fast_tokenizer


def _iter_hf_texts(
    dataset_iterable: Iterable[dict[str, Any]],
    text_field: str,
) -> Iterable[str]:
    for row in dataset_iterable:
        text = row.get(text_field)
        if isinstance(text, str) and text:
            yield text


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a Hugging Face compatible Japanese BPE tokenizer with chat tokens."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional YAML config file (reads dataset/text_field/tokenizer_name defaults).",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Hugging Face dataset name (default: KantaHayashiAI/ClimbMix-Ja).",
    )
    parser.add_argument(
        "--dataset-config",
        type=str,
        default=None,
        help="Optional Hugging Face dataset subset/config name.",
    )
    parser.add_argument("--split", type=str, default=None, help="Dataset split.")
    parser.add_argument("--text-field", type=str, default=None, help="Text column name.")
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=32000,
        help="Target vocabulary size (default: 32000).",
    )
    parser.add_argument(
        "--min-frequency",
        type=int,
        default=2,
        help="Minimum subword merge frequency (default: 2).",
    )
    parser.add_argument(
        "--max-docs",
        type=int,
        default=100000,
        help="Maximum documents to stream for tokenizer training (default: 100000).",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=150000000,
        help="Maximum characters to stream for tokenizer training (default: 150000000).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for tokenizer.json and Hugging Face files.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1000,
        help="Iterator batch size for BPE trainer (default: 1000).",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Pass trust_remote_code=True to datasets.load_dataset.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    data_cfg: dict[str, Any] = {}
    if args.config is not None:
        full_cfg = load_yaml_config(args.config)
        data_cfg = dict(full_cfg.get("data", {}))

    dataset_name = args.dataset or data_cfg.get("dataset") or "KantaHayashiAI/ClimbMix-Ja"
    dataset_config = (
        args.dataset_config
        if args.dataset_config is not None
        else data_cfg.get("dataset_config")
    )
    split = args.split or data_cfg.get("split") or "train"
    text_field = args.text_field or data_cfg.get("text_field") or "text"
    output_dir = (
        args.output_dir
        or data_cfg.get("tokenizer_name")
        or "data/ja_100m/tokenizer"
    )
    max_docs = args.max_docs if args.max_docs > 0 else None
    max_chars = args.max_chars if args.max_chars > 0 else None

    from datasets import load_dataset

    print(
        f"[train_tokenizer] dataset={dataset_name} (config={dataset_config}, split={split}), "
        f"vocab_size={args.vocab_size}, max_docs={max_docs}, max_chars={max_chars}, "
        f"output_dir={output_dir}"
    )

    ds_kwargs: dict[str, Any] = {"split": split, "streaming": True}
    if args.trust_remote_code:
        ds_kwargs["trust_remote_code"] = True
    ds = load_dataset(dataset_name, name=dataset_config, **ds_kwargs)

    tokenizer = train_bpe_tokenizer(
        text_iter=_iter_hf_texts(ds, text_field),
        output_dir=output_dir,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        max_docs=max_docs,
        max_chars=max_chars,
        batch_size=args.batch_size,
        show_progress=True,
    )
    print(
        f"[train_tokenizer] Saved Hugging Face tokenizer (vocab_size={len(tokenizer)}, "
        f"special_tokens={tokenizer.all_special_tokens}) to {output_dir}"
    )


if __name__ == "__main__":
    main()
