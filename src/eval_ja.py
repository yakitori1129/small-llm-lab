from __future__ import annotations

import argparse
import gc
import json
import math
import re
import sys
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.chat_format import IGNORE_INDEX, encode_no_special
from src.generate import load_model_from_checkpoint
from src.model import SmallLM
from src.train import resolve_device_and_dtype


def resolve_eval_device_and_dtype(
    device_str: str = "auto",
    dtype_str: str = "auto",
) -> tuple[torch.device, torch.dtype, bool]:
    """Resolve device and dtype for inference, choosing bf16/fp16 on CUDA or fp32 on CPU."""
    if dtype_str.lower() == "auto":
        if device_str == "auto":
            target_is_cuda = torch.cuda.is_available()
        else:
            probe = torch.device(device_str)
            if probe.type == "cuda" and not torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA device requested, but torch.cuda.is_available() is False."
                )
            target_is_cuda = probe.type == "cuda"

        if target_is_cuda:
            chosen = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
        else:
            chosen = "fp32"
        return resolve_device_and_dtype(device_str, chosen)

    return resolve_device_and_dtype(device_str, dtype_str)


def _get_pad_id(tokenizer: Any) -> int:
    for attr in ("pad_token_id", "eos_token_id", "bos_token_id"):
        val = getattr(tokenizer, attr, None)
        if isinstance(val, int) and val >= 0:
            return val
    return 0


def load_bpb_texts_from_file(
    path: str | Path,
    max_docs: int | None = None,
) -> list[str]:
    """Load evaluation texts from a local .txt (paragraph-separated) or .jsonl file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"BPB text file not found: {file_path}")

    texts: list[str] = []
    if file_path.suffix.lower() == ".jsonl":
        with file_path.open("r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        val = obj.get("text")
                        if val is None:
                            val = obj.get("content")
                        text = str(val).strip() if isinstance(val, str) else ""
                    else:
                        text = str(obj).strip()
                except json.JSONDecodeError:
                    text = line
                if text:
                    texts.append(text)
                    if max_docs is not None and len(texts) >= max_docs:
                        break
        return texts

    content = file_path.read_text(encoding="utf-8")
    for block in re.split(r"\n\s*\n+", content):
        stripped = block.strip()
        if stripped:
            texts.append(stripped)
            if max_docs is not None and len(texts) >= max_docs:
                break
    return texts


def load_bpb_texts_from_hf(
    dataset_name: str = "wikimedia/wikipedia",
    dataset_config: str | None = "20231101.ja",
    split: str = "train",
    text_field: str = "text",
    max_docs: int = 200,
) -> list[str]:
    """Stream fixed evaluation texts from a Hugging Face dataset."""
    from datasets import load_dataset

    ds = load_dataset(
        dataset_name,
        name=dataset_config,
        split=split,
        streaming=True,
    )
    texts: list[str] = []
    for row in ds:
        val = row.get(text_field)
        if isinstance(val, str):
            stripped = val.strip()
            if stripped:
                texts.append(stripped)
                if max_docs > 0 and len(texts) >= max_docs:
                    break
    return texts


def _build_bpb_windows(
    seq: list[int],
    max_seq_len: int,
    effective_stride: int,
) -> list[tuple[list[int], list[int]]]:
    """Split token sequence into sliding causal windows scoring each target token once."""
    n = len(seq)
    if n < 2:
        return []

    windows: list[tuple[list[int], list[int]]] = []
    scored_until = 1  # index 0 serves as initial context; targets begin at index 1

    while scored_until < n:
        end = min(n, scored_until + (max_seq_len if scored_until == 1 else effective_stride))
        start = max(0, end - (max_seq_len + 1))
        win = seq[start:end]
        input_ids = win[:-1]
        targets = list(win[1:])

        mask_prefix = max(0, scored_until - (start + 1))
        for idx in range(mask_prefix):
            targets[idx] = IGNORE_INDEX

        windows.append((input_ids, targets))
        scored_until = end

    return windows


def _eval_bpb_batch(
    model: SmallLM,
    batch_windows: list[tuple[list[int], list[int]]],
    pad_id: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
) -> tuple[float, int]:
    max_len = max(len(x) for x, _ in batch_windows)
    padded_x = [x + [pad_id] * (max_len - len(x)) for x, _ in batch_windows]
    padded_y = [y + [IGNORE_INDEX] * (max_len - len(y)) for _, y in batch_windows]

    x_tensor = torch.tensor(padded_x, dtype=torch.long, device=device)
    y_tensor = torch.tensor(padded_y, dtype=torch.long, device=device)

    with torch.inference_mode():
        with torch.amp.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=use_amp,
        ):
            logits, _ = model(x_tensor)

        nll_sum = float(
            F.cross_entropy(
                logits.float().view(-1, logits.size(-1)),
                y_tensor.view(-1),
                ignore_index=IGNORE_INDEX,
                reduction="sum",
            ).item()
        )
    token_count = int((y_tensor != IGNORE_INDEX).sum().item())
    return nll_sum, token_count


def evaluate_bpb(
    model: SmallLM,
    tokenizer: Any,
    texts: Iterable[str],
    device: torch.device,
    amp_dtype: torch.dtype = torch.float32,
    use_amp: bool = False,
    batch_size: int = 8,
    stride: int | None = None,
    source_label: str = "custom",
) -> dict[str, Any]:
    """Measure exact Bits Per Byte (BPB), token loss, and Perplexity over texts."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    max_seq_len = model.config.max_seq_len
    effective_stride = (
        max(1, min(int(stride), max_seq_len))
        if stride is not None
        else max(1, max_seq_len // 2)
    )
    pad_id = _get_pad_id(tokenizer)
    eos_id = getattr(tokenizer, "eos_token_id", None)

    was_training = model.training
    model.eval()

    num_docs = 0
    total_utf8_bytes = 0
    total_nll_nats = 0.0
    total_tokens = 0
    pending_windows: list[tuple[list[int], list[int]]] = []

    try:
        for doc in texts:
            if not isinstance(doc, str):
                continue
            stripped = doc.strip()
            if not stripped:
                continue

            doc_ids = encode_no_special(tokenizer, stripped)
            if not doc_ids:
                continue

            if isinstance(eos_id, int) and eos_id >= 0:
                seq = [eos_id, *doc_ids]
            else:
                if len(doc_ids) < 2:
                    continue
                seq = doc_ids

            num_docs += 1
            total_utf8_bytes += len(stripped.encode("utf-8"))

            for win in _build_bpb_windows(seq, max_seq_len=max_seq_len, effective_stride=effective_stride):
                pending_windows.append(win)
                if len(pending_windows) >= batch_size:
                    batch_nll, batch_toks = _eval_bpb_batch(
                        model,
                        pending_windows,
                        pad_id=pad_id,
                        device=device,
                        amp_dtype=amp_dtype,
                        use_amp=use_amp,
                    )
                    total_nll_nats += batch_nll
                    total_tokens += batch_toks
                    pending_windows.clear()

        if pending_windows:
            batch_nll, batch_toks = _eval_bpb_batch(
                model,
                pending_windows,
                pad_id=pad_id,
                device=device,
                amp_dtype=amp_dtype,
                use_amp=use_amp,
            )
            total_nll_nats += batch_nll
            total_tokens += batch_toks
            pending_windows.clear()
    finally:
        if was_training:
            model.train()

    if total_tokens == 0 or total_utf8_bytes == 0:
        raise ValueError("No valid tokens or UTF-8 bytes were scored for BPB evaluation.")

    mean_loss = total_nll_nats / float(total_tokens)
    perplexity = math.exp(min(mean_loss, 100.0))
    bpb = total_nll_nats / (math.log(2.0) * float(total_utf8_bytes))

    return {
        "source": source_label,
        "num_docs": num_docs,
        "total_utf8_bytes": total_utf8_bytes,
        "total_tokens": total_tokens,
        "total_nll_nats": total_nll_nats,
        "mean_loss": mean_loss,
        "perplexity": perplexity,
        "bpb": bpb,
        "stride": effective_stride,
    }


def load_jcommonsenseqa_from_hf(
    dataset_name: str = "sbintuitions/JCommonsenseQA",
    split: str = "validation",
    max_samples: int | None = None,
) -> list[dict[str, Any]]:
    """Load JCommonsenseQA rows from Hugging Face Datasets."""
    from datasets import load_dataset

    ds = load_dataset(dataset_name, split=split)
    rows: list[dict[str, Any]] = []
    for row in ds:
        rows.append(dict(row))
        if max_samples is not None and len(rows) >= max_samples:
            break
    return rows


def _extract_jcqa_item(record: dict[str, Any]) -> tuple[str, list[str], int]:
    if "question" not in record:
        raise KeyError("JCommonsenseQA record missing 'question' field.")
    if "label" not in record:
        raise KeyError("JCommonsenseQA record missing 'label' field.")

    question = str(record["question"])
    if "choice0" in record:
        choices: list[str] = []
        idx = 0
        while f"choice{idx}" in record:
            choices.append(str(record[f"choice{idx}"]))
            idx += 1
    elif "choices" in record and isinstance(record["choices"], list):
        choices = [str(c) for c in record["choices"]]
    else:
        raise KeyError("JCommonsenseQA record must contain 'choice0..4' or 'choices'.")

    label = int(record["label"])
    if not 0 <= label < len(choices):
        raise ValueError(
            f"JCommonsenseQA label {label} out of range for {len(choices)} choices."
        )
    return question, choices, label


def _score_choice_batch(
    model: SmallLM,
    candidates: list[tuple[list[int], list[int]]],
    pad_id: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
) -> list[float]:
    max_len = max(len(x) for x, _ in candidates)
    padded_x = [x + [pad_id] * (max_len - len(x)) for x, _ in candidates]
    padded_y = [y + [IGNORE_INDEX] * (max_len - len(y)) for _, y in candidates]

    x_tensor = torch.tensor(padded_x, dtype=torch.long, device=device)
    y_tensor = torch.tensor(padded_y, dtype=torch.long, device=device)

    with torch.inference_mode():
        with torch.amp.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=use_amp,
        ):
            logits, _ = model(x_tensor)

        per_tok_nll = F.cross_entropy(
            logits.float().view(-1, logits.size(-1)),
            y_tensor.view(-1),
            ignore_index=IGNORE_INDEX,
            reduction="none",
        ).view(x_tensor.size(0), x_tensor.size(1))

        active_mask = (y_tensor != IGNORE_INDEX).float()
        seq_nll = (per_tok_nll * active_mask).sum(dim=1)

    return [-float(v) for v in seq_nll.tolist()]


def evaluate_jcommonsenseqa(
    model: SmallLM,
    tokenizer: Any,
    records: Iterable[dict[str, Any]],
    device: torch.device,
    amp_dtype: torch.dtype = torch.float32,
    use_amp: bool = False,
    batch_size: int = 8,
    norm_mode: str = "byte",
    prompt_template: str = "質問: {question}\n回答: ",
    dataset_label: str = "sbintuitions/JCommonsenseQA",
    split_label: str = "validation",
) -> dict[str, Any]:
    """Evaluate 5-choice JCommonsenseQA via conditional log-likelihood (acc_raw & acc_norm)."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if norm_mode not in ("byte", "token"):
        raise ValueError(f"norm_mode must be 'byte' or 'token', got '{norm_mode}'")

    max_seq_len = model.config.max_seq_len
    pad_id = _get_pad_id(tokenizer)
    fallback_ctx_id = _get_pad_id(tokenizer)

    prepared_items: list[tuple[int, int]] = []  # (label, num_choices)
    candidate_inputs: list[tuple[list[int], list[int]]] = []
    candidate_norms: list[int] = []

    for record in records:
        question, choices, label = _extract_jcqa_item(record)
        prompt_text = prompt_template.format(question=question)
        prompt_ids_full = encode_no_special(tokenizer, prompt_text)
        if not prompt_ids_full:
            prompt_ids_full = [fallback_ctx_id]

        valid_choices_count = 0
        for choice in choices:
            choice_ids = encode_no_special(tokenizer, choice)
            if not choice_ids:
                choice_ids = [fallback_ctx_id]
            if len(choice_ids) > max_seq_len:
                choice_ids = choice_ids[:max_seq_len]

            max_prompt_len = max(1, max_seq_len + 1 - len(choice_ids))
            prompt_ids = (
                prompt_ids_full[-max_prompt_len:]
                if len(prompt_ids_full) > max_prompt_len
                else list(prompt_ids_full)
            )
            full_ids = prompt_ids + choice_ids
            input_ids = full_ids[:-1]
            targets = [IGNORE_INDEX] * (len(prompt_ids) - 1) + choice_ids

            candidate_inputs.append((input_ids, targets))
            norm_len = (
                max(1, len(choice.encode("utf-8")))
                if norm_mode == "byte"
                else max(1, len(choice_ids))
            )
            candidate_norms.append(norm_len)
            valid_choices_count += 1

        prepared_items.append((label, valid_choices_count))

    if not prepared_items:
        raise ValueError("No records provided for JCommonsenseQA evaluation.")

    was_training = model.training
    model.eval()
    raw_log_likelihoods: list[float] = []
    try:
        for start in range(0, len(candidate_inputs), batch_size):
            batch = candidate_inputs[start : start + batch_size]
            raw_log_likelihoods.extend(
                _score_choice_batch(
                    model,
                    batch,
                    pad_id=pad_id,
                    device=device,
                    amp_dtype=amp_dtype,
                    use_amp=use_amp,
                )
            )
    finally:
        if was_training:
            model.train()

    correct_raw = 0
    correct_norm = 0
    total_choices = 0
    cursor = 0

    for label, num_choices in prepared_items:
        raw_scores = raw_log_likelihoods[cursor : cursor + num_choices]
        norm_divs = candidate_norms[cursor : cursor + num_choices]
        norm_scores = [ll / float(div) for ll, div in zip(raw_scores, norm_divs)]
        cursor += num_choices
        total_choices += num_choices

        pred_raw = max(range(num_choices), key=lambda idx: raw_scores[idx])
        pred_norm = max(range(num_choices), key=lambda idx: norm_scores[idx])
        if pred_raw == label:
            correct_raw += 1
        if pred_norm == label:
            correct_norm += 1

    num_samples = len(prepared_items)
    avg_choices = float(total_choices) / float(num_samples)
    random_baseline = 1.0 / avg_choices
    acc_raw = float(correct_raw) / float(num_samples)
    acc_norm = float(correct_norm) / float(num_samples)

    return {
        "dataset": dataset_label,
        "split": split_label,
        "num_samples": num_samples,
        "correct_raw": correct_raw,
        "correct_norm": correct_norm,
        "acc_raw": acc_raw,
        "acc_norm": acc_norm,
        "norm_mode": norm_mode,
        "random_baseline": random_baseline,
        "acc_raw_delta_vs_random": acc_raw - random_baseline,
        "acc_norm_delta_vs_random": acc_norm - random_baseline,
    }


def _infer_model_name(checkpoint_path: str | Path) -> str:
    p = Path(checkpoint_path)
    if p.is_file():
        if p.stem in ("latest", "prev") and p.parent.name:
            return p.parent.name
        return p.stem
    return p.name or "model"


def _sanitize_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip()).strip("._")
    return cleaned or "eval_result"


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    name: str | None = None,
    tokenizer: Any | None = None,
    tokenizer_name: str | None = None,
    device_str: str = "auto",
    dtype_str: str = "auto",
    batch_size: int = 8,
    bpb_texts: Iterable[str] | None = None,
    bpb_source_label: str = "wikimedia/wikipedia (20231101.ja)",
    bpb_stride: int | None = None,
    run_bpb: bool = True,
    jcqa_records: Iterable[dict[str, Any]] | None = None,
    jcqa_dataset_label: str = "sbintuitions/JCommonsenseQA",
    jcqa_split_label: str = "validation",
    jcqa_norm_mode: str = "byte",
    run_jcqa: bool = True,
) -> dict[str, Any]:
    """Evaluate a checkpoint on Japanese BPB/PPL and/or JCommonsenseQA."""
    device, amp_dtype, use_amp = resolve_eval_device_and_dtype(device_str, dtype_str)
    model, ckpt = load_model_from_checkpoint(checkpoint_path, device=device)

    resolved_tok_name = tokenizer_name
    if resolved_tok_name is None:
        resolved_tok_name = ckpt.get("config", {}).get("data", {}).get("tokenizer_name")

    if tokenizer is None:
        if not resolved_tok_name:
            raise ValueError(
                "Tokenizer could not be inferred from checkpoint; pass --tokenizer explicitly."
            )
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(resolved_tok_name))
    elif resolved_tok_name is None:
        resolved_tok_name = getattr(tokenizer, "name_or_path", None)

    model_name = name or _infer_model_name(checkpoint_path)
    total_params = model.num_parameters(non_embedding=False)
    active_params = model.num_active_parameters(non_embedding=False, include_mtp=False)
    non_emb_params = model.num_parameters(non_embedding=True)

    print(
        f"\n[eval_ja] Model={model_name} | ckpt={checkpoint_path} (step={ckpt.get('step', '?')}) | "
        f"params={total_params:,} ({total_params / 1e6:.2f}M) | "
        f"active={active_params:,} ({active_params / 1e6:.2f}M) | "
        f"vocab={model.config.vocab_size} | device={device} ({amp_dtype})"
    )

    bpb_result: dict[str, Any] | None = None
    if run_bpb:
        if bpb_texts is None:
            raise ValueError("bpb_texts must be provided when run_bpb=True.")
        bpb_result = evaluate_bpb(
            model,
            tokenizer=tokenizer,
            texts=bpb_texts,
            device=device,
            amp_dtype=amp_dtype,
            use_amp=use_amp,
            batch_size=batch_size,
            stride=bpb_stride,
            source_label=bpb_source_label,
        )
        print(
            f"  [BPB] docs={bpb_result['num_docs']} | bytes={bpb_result['total_utf8_bytes']:,} | "
            f"tokens={bpb_result['total_tokens']:,} | mean_loss={bpb_result['mean_loss']:.4f} | "
            f"PPL={bpb_result['perplexity']:.2f} | BPB={bpb_result['bpb']:.4f}"
        )

    jcqa_result: dict[str, Any] | None = None
    if run_jcqa:
        if jcqa_records is None:
            raise ValueError("jcqa_records must be provided when run_jcqa=True.")
        jcqa_result = evaluate_jcommonsenseqa(
            model,
            tokenizer=tokenizer,
            records=jcqa_records,
            device=device,
            amp_dtype=amp_dtype,
            use_amp=use_amp,
            batch_size=batch_size,
            norm_mode=jcqa_norm_mode,
            dataset_label=jcqa_dataset_label,
            split_label=jcqa_split_label,
        )
        rand_pct = jcqa_result["random_baseline"] * 100.0
        raw_pct = jcqa_result["acc_raw"] * 100.0
        norm_pct = jcqa_result["acc_norm"] * 100.0
        raw_diff = jcqa_result["acc_raw_delta_vs_random"] * 100.0
        norm_diff = jcqa_result["acc_norm_delta_vs_random"] * 100.0
        print(
            f"  [JCommonsenseQA] samples={jcqa_result['num_samples']} (random={rand_pct:.1f}%) | "
            f"acc_raw={raw_pct:.2f}% ({raw_diff:+.2f}pt) | "
            f"acc_norm({jcqa_norm_mode})={norm_pct:.2f}% ({norm_diff:+.2f}pt)"
        )

    result: dict[str, Any] = {
        "name": model_name,
        "checkpoint": str(checkpoint_path),
        "step": int(ckpt["step"]) if "step" in ckpt else None,
        "tokens_seen": int(ckpt["tokens_seen"]) if "tokens_seen" in ckpt else None,
        "tokenizer": str(resolved_tok_name) if resolved_tok_name else None,
        "num_parameters": total_params,
        "active_parameters": active_params,
        "non_embedding_parameters": non_emb_params,
        "use_moe": bool(model.config.use_moe),
        "vocab_size": model.config.vocab_size,
        "max_seq_len": model.config.max_seq_len,
        "device": str(device),
        "dtype": str(amp_dtype).replace("torch.", ""),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "bpb": bpb_result,
        "jcommonsenseqa": jcqa_result,
    }

    del model
    gc.collect()
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result


def save_eval_result(
    result: dict[str, Any],
    output_dir: str | Path = "eval_results",
) -> Path:
    """Persist an evaluation result dict to `<output_dir>/<name>.json`."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    filename = _sanitize_filename(str(result.get("name", "eval_result"))) + ".json"
    out_path = out_dir / filename
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    return out_path


def load_eval_results(paths: Iterable[str | Path]) -> list[dict[str, Any]]:
    """Load saved evaluation JSON files from explicit file paths or directories."""
    loaded: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            candidates = sorted(p.glob("*.json"))
        elif p.is_file():
            candidates = [p]
        else:
            raise FileNotFoundError(f"Evaluation result path not found: {p}")

        for item in candidates:
            resolved = item.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            with item.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                loaded.append(data)
    return loaded


def format_comparison_table(results: list[dict[str, Any]]) -> str:
    """Format an aligned comparison table across evaluated models."""
    if not results:
        return "[eval_ja] No evaluation results to compare."

    headers = [
        "Model",
        "Params",
        "Vocab",
        "BPB (↓)",
        "PPL (↓)",
        "JCQA raw",
        "JCQA norm",
        "Δnorm vs 20%",
    ]
    rows: list[list[str]] = []
    for r in results:
        params = r.get("num_parameters")
        params_str = f"{params / 1e6:.2f}M" if isinstance(params, (int, float)) else "N/A"
        vocab = r.get("vocab_size")
        vocab_str = str(vocab) if vocab is not None else "N/A"

        bpb_info = r.get("bpb") or {}
        bpb_val = bpb_info.get("bpb")
        ppl_val = bpb_info.get("perplexity")
        bpb_str = f"{bpb_val:.4f}" if isinstance(bpb_val, (int, float)) else "N/A"
        ppl_str = f"{ppl_val:.2f}" if isinstance(ppl_val, (int, float)) else "N/A"

        jcqa_info = r.get("jcommonsenseqa") or {}
        raw_val = jcqa_info.get("acc_raw")
        norm_val = jcqa_info.get("acc_norm")
        delta_val = jcqa_info.get("acc_norm_delta_vs_random")
        raw_str = f"{raw_val * 100:.2f}%" if isinstance(raw_val, (int, float)) else "N/A"
        norm_str = f"{norm_val * 100:.2f}%" if isinstance(norm_val, (int, float)) else "N/A"
        delta_str = f"{delta_val * 100:+.2f}pt" if isinstance(delta_val, (int, float)) else "N/A"

        rows.append(
            [
                str(r.get("name", "unknown")),
                params_str,
                vocab_str,
                bpb_str,
                ppl_str,
                raw_str,
                norm_str,
                delta_str,
            ]
        )

    widths = [max(len(headers[c]), *(len(row[c]) for row in rows)) for c in range(len(headers))]

    def _fmt_row(vals: list[str]) -> str:
        cells = []
        for idx, val in enumerate(vals):
            cells.append(val.ljust(widths[idx]) if idx == 0 else val.rjust(widths[idx]))
        return "| " + " | ".join(cells) + " |"

    sep = "|-" + "-|-".join("-" * w for w in widths) + "-|"
    lines = [_fmt_row(headers), sep]
    for row in rows:
        lines.append(_fmt_row(row))
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Japanese SmallLM checkpoints (BPB, Perplexity, JCommonsenseQA)."
    )
    parser.add_argument(
        "--checkpoint",
        nargs="+",
        action="extend",
        default=[],
        help="One or more checkpoint .pt files or checkpoint directories.",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        help="Hugging Face tokenizer path/name (inferred from checkpoint config if omitted).",
    )
    parser.add_argument(
        "--name",
        nargs="+",
        action="extend",
        default=[],
        help="Display/output name(s) corresponding to --checkpoint.",
    )
    parser.add_argument(
        "--compare",
        nargs="*",
        default=None,
        help="Compare saved JSON files or directories (defaults to --output-dir if no paths given).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="eval_results",
        help="Directory to store JSON evaluation results (default: eval_results).",
    )
    parser.add_argument("--device", type=str, default="auto", help="Device (auto, cuda, cpu).")
    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        help="Inference precision (auto, bf16, fp16, fp32).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Evaluation mini-batch size (default: 8).",
    )

    parser.add_argument("--skip-bpb", action="store_true", help="Skip BPB/PPL evaluation.")
    parser.add_argument(
        "--bpb-dataset",
        type=str,
        default="wikimedia/wikipedia",
        help="Hugging Face dataset for BPB evaluation (default: wikimedia/wikipedia).",
    )
    parser.add_argument(
        "--bpb-dataset-config",
        type=str,
        default="20231101.ja",
        help="Hugging Face dataset subset/config (default: 20231101.ja).",
    )
    parser.add_argument("--bpb-split", type=str, default="train")
    parser.add_argument("--bpb-text-field", type=str, default="text")
    parser.add_argument(
        "--bpb-docs",
        type=int,
        default=200,
        help="Number of fixed leading documents for BPB evaluation (default: 200).",
    )
    parser.add_argument(
        "--bpb-text-file",
        type=str,
        default=None,
        help="Optional local .txt or .jsonl file to use instead of Hugging Face streaming.",
    )
    parser.add_argument(
        "--bpb-stride",
        type=int,
        default=None,
        help="Optional sliding-window stride for long documents (default: max_seq_len // 2).",
    )

    parser.add_argument("--skip-jcqa", action="store_true", help="Skip JCommonsenseQA.")
    parser.add_argument(
        "--jcqa-dataset",
        type=str,
        default="sbintuitions/JCommonsenseQA",
        help="JCommonsenseQA dataset name (default: sbintuitions/JCommonsenseQA).",
    )
    parser.add_argument("--jcqa-split", type=str, default="validation")
    parser.add_argument(
        "--jcqa-max-samples",
        type=int,
        default=None,
        help="Optional cap on JCommonsenseQA validation rows (default: all).",
    )
    parser.add_argument(
        "--jcqa-norm",
        choices=("byte", "token"),
        default="byte",
        help="Length normalization divisor for acc_norm (default: byte).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    if not args.checkpoint and args.compare is None:
        raise SystemExit("Error: specify --checkpoint and/or --compare.")

    if args.name and len(args.name) != len(args.checkpoint):
        raise ValueError(
            f"Number of --name values ({len(args.name)}) must match "
            f"number of --checkpoint values ({len(args.checkpoint)})."
        )

    evaluated_results: list[dict[str, Any]] = []
    if args.checkpoint:
        run_bpb = not args.skip_bpb
        run_jcqa = not args.skip_jcqa
        if not run_bpb and not run_jcqa:
            raise ValueError("Cannot skip both BPB and JCommonsenseQA.")

        bpb_texts: list[str] | None = None
        bpb_source_label = ""
        if run_bpb:
            if args.bpb_text_file:
                bpb_texts = load_bpb_texts_from_file(
                    args.bpb_text_file,
                    max_docs=args.bpb_docs if args.bpb_docs > 0 else None,
                )
                bpb_source_label = str(args.bpb_text_file)
            else:
                bpb_cfg = args.bpb_dataset_config if args.bpb_dataset_config != "none" else None
                bpb_texts = load_bpb_texts_from_hf(
                    dataset_name=args.bpb_dataset,
                    dataset_config=bpb_cfg,
                    split=args.bpb_split,
                    text_field=args.bpb_text_field,
                    max_docs=args.bpb_docs,
                )
                bpb_source_label = (
                    f"{args.bpb_dataset} ({bpb_cfg})" if bpb_cfg else args.bpb_dataset
                )

        jcqa_records: list[dict[str, Any]] | None = None
        if run_jcqa:
            jcqa_records = load_jcommonsenseqa_from_hf(
                dataset_name=args.jcqa_dataset,
                split=args.jcqa_split,
                max_samples=args.jcqa_max_samples,
            )

        used_names: set[str] = set()
        for idx, ckpt_path in enumerate(args.checkpoint):
            if args.name:
                model_name = args.name[idx]
            else:
                base_name = _infer_model_name(ckpt_path)
                model_name = base_name
                suffix = 2
                while model_name in used_names:
                    model_name = f"{base_name}_{suffix}"
                    suffix += 1
            used_names.add(model_name)

            res = evaluate_checkpoint(
                checkpoint_path=ckpt_path,
                name=model_name,
                tokenizer_name=args.tokenizer,
                device_str=args.device,
                dtype_str=args.dtype,
                batch_size=args.batch_size,
                bpb_texts=bpb_texts,
                bpb_source_label=bpb_source_label,
                bpb_stride=args.bpb_stride,
                run_bpb=run_bpb,
                jcqa_records=jcqa_records,
                jcqa_dataset_label=args.jcqa_dataset,
                jcqa_split_label=args.jcqa_split,
                jcqa_norm_mode=args.jcqa_norm,
                run_jcqa=run_jcqa,
            )
            saved_path = save_eval_result(res, output_dir=args.output_dir)
            print(f"  [saved] {saved_path}")
            evaluated_results.append(res)

    compare_results: list[dict[str, Any]] = []
    if args.compare is not None:
        compare_targets = args.compare if len(args.compare) > 0 else [args.output_dir]
        compare_results = load_eval_results(compare_targets)

    # Merge newly evaluated + compared results deduplicated by model name (latest wins)
    merged_by_name: dict[str, dict[str, Any]] = {}
    for item in compare_results:
        merged_by_name[str(item.get("name", id(item)))] = item
    for item in evaluated_results:
        merged_by_name[str(item.get("name", id(item)))] = item
    all_results = list(merged_by_name.values())

    if args.compare is not None or len(all_results) > 1:
        print("\n=== Japanese LLM Evaluation Comparison ===")
        print(format_comparison_table(all_results))


if __name__ == "__main__":
    main()
