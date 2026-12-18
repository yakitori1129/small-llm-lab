from __future__ import annotations

import argparse
import math
import random
import sys
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.chat_format import (
    IGNORE_INDEX,
    build_chat_prompt_ids,
    encode_sft_example,
    format_user_message,
    get_special_token_ids,
)
from src.config import apply_overrides, find_latest_checkpoint, load_yaml_config
from src.model import ModelConfig, SmallLM
from src.train import (
    _make_grad_scaler,
    append_metrics_jsonl,
    build_optimizer,
    configure_optimizer,
    evaluate,
    format_duration,
    get_lr,
    load_checkpoint,
    resolve_device_and_dtype,
    save_checkpoint,
    set_seed,
    strip_orig_mod_prefix,
)


def _extract_turns_from_messages(messages: list[dict[str, Any]]) -> list[tuple[str, str]] | None:
    turns: list[tuple[str, str]] = []
    pending_user: str | None = None
    for msg in messages:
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
    return turns or None


def extract_turns_from_record(
    record: dict[str, Any],
    data_cfg: dict[str, Any],
) -> list[tuple[str, str]] | None:
    """Convert a dataset row (Dolly-style or chat messages) into (user, assistant) turns."""
    messages_field = data_cfg.get("messages_field")
    if messages_field and isinstance(record.get(str(messages_field)), list):
        return _extract_turns_from_messages(record[str(messages_field)])

    instruction_field = str(data_cfg.get("instruction_field", "instruction"))
    input_field = str(data_cfg.get("input_field", "input"))
    output_field = str(data_cfg.get("output_field", "output"))

    inst = record.get(instruction_field)
    inp = record.get(input_field)
    out = record.get(output_field)

    if not isinstance(inst, str) or not inst.strip():
        return None
    if not isinstance(out, str) or not out.strip():
        return None

    user_msg = format_user_message(inst, inp if isinstance(inp, str) else None)
    return [(user_msg, out.strip())]


class SFTDataset(Dataset[tuple[list[int], list[int]]]):
    """In-memory dataset of token-encoded SFT examples."""

    def __init__(self, examples: list[tuple[list[int], list[int]]]) -> None:
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        return self.examples[idx]


def make_sft_collate_fn(
    pad_token_id: int,
    max_seq_len: int,
    pad_to_max: bool = False,
) -> Callable[[list[tuple[list[int], list[int]]]], tuple[torch.Tensor, torch.Tensor]]:
    """Create a batch collator padding input_ids with pad_token_id and targets with -100."""

    def _collate(batch: list[tuple[list[int], list[int]]]) -> tuple[torch.Tensor, torch.Tensor]:
        target_len = max_seq_len if pad_to_max else max(len(x) for x, _ in batch)
        target_len = min(target_len, max_seq_len)

        padded_x: list[list[int]] = []
        padded_y: list[list[int]] = []
        for x, y in batch:
            x_trim = x[:target_len]
            y_trim = y[:target_len]
            pad_len = target_len - len(x_trim)
            padded_x.append(x_trim + [pad_token_id] * pad_len)
            padded_y.append(y_trim + [IGNORE_INDEX] * pad_len)

        return (
            torch.tensor(padded_x, dtype=torch.long),
            torch.tensor(padded_y, dtype=torch.long),
        )

    return _collate


@torch.no_grad()
def run_sft_sample_generation(
    raw_model: SmallLM,
    tokenizer: Any,
    sampling_cfg: dict[str, Any],
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    step: int,
) -> None:
    """Generate and print sample chat replies during SFT."""
    prompts = sampling_cfg.get("prompts") or []
    if not prompts:
        return

    special_ids = get_special_token_ids(tokenizer)
    eos_id = special_ids["eos_id"]
    user_id = special_ids["user_id"]
    max_new_tokens = int(sampling_cfg.get("max_new_tokens", 128))
    temperature = float(sampling_cfg.get("temperature", 0.7))
    top_k = sampling_cfg.get("top_k", 40)
    top_p = sampling_cfg.get("top_p", 0.9)

    print(f"\n--- SFT Sample Chat @ step {step} ---", flush=True)
    for prompt in prompts:
        prompt_ids = build_chat_prompt_ids(
            tokenizer,
            history=[],
            user_message=str(prompt),
            max_prompt_tokens=max(3, raw_model.config.max_seq_len - 1),
        )
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        with torch.amp.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=use_amp,
        ):
            output_ids = raw_model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=int(top_k) if top_k is not None else None,
                top_p=float(top_p) if top_p is not None else None,
                eos_token_id=eos_id,
            )

        gen_tokens = output_ids[0, len(prompt_ids) :].tolist()
        clean_tokens: list[int] = []
        for tid in gen_tokens:
            if tid in (eos_id, user_id):
                break
            clean_tokens.append(tid)
        reply = tokenizer.decode(clean_tokens, skip_special_tokens=True).strip()
        print(f"[User] {prompt}\n[Assistant] {reply}\n", flush=True)


def sft_train(
    config: dict[str, Any],
    records: Iterable[dict[str, Any]] | None = None,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Run Supervised Fine-Tuning (SFT) starting from a pretrained SmallLM checkpoint."""
    seed = int(config.get("seed", 42))
    set_seed(seed)

    sft_cfg = dict(config.get("sft", {}))
    data_cfg = dict(config.get("data", {}))
    train_cfg = dict(config.get("train", {}))
    sampling_cfg = dict(config.get("sampling", {}))

    init_from = sft_cfg.get("init_from")
    if not init_from:
        raise ValueError("sft.init_from must specify a pretrained checkpoint path or directory.")

    device, amp_dtype, use_amp = resolve_device_and_dtype(
        str(train_cfg.get("device", "auto")),
        str(train_cfg.get("dtype", "bf16")),
    )
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    resolved_init = find_latest_checkpoint(str(init_from))
    if resolved_init is None:
        raise FileNotFoundError(f"Pretrained checkpoint not found at: {init_from}")

    init_ckpt = torch.load(resolved_init, map_location=device, weights_only=False)
    model_cfg = ModelConfig.from_dict(init_ckpt["model_config"])

    tokenizer_name = (
        data_cfg.get("tokenizer_name")
        or init_ckpt.get("config", {}).get("data", {}).get("tokenizer_name")
    )
    if tokenizer is None:
        if not tokenizer_name:
            raise ValueError(
                "Tokenizer could not be resolved; set data.tokenizer_name in SFT config."
            )
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_name))

    if tokenizer_name is None:
        tokenizer_name = getattr(tokenizer, "name_or_path", None)

    special_ids = get_special_token_ids(tokenizer)
    pad_token_id = special_ids["pad_id"]

    sft_max_seq_len = min(
        int(data_cfg.get("max_seq_len", model_cfg.max_seq_len)),
        model_cfg.max_seq_len,
    )

    if records is None:
        from datasets import load_dataset

        dataset_name = data_cfg.get("dataset") or "kunishou/databricks-dolly-15k-ja"
        dataset_config = data_cfg.get("dataset_config")
        split = data_cfg.get("split") or "train"
        ds_kwargs: dict[str, Any] = {"split": split}
        if data_cfg.get("trust_remote_code"):
            ds_kwargs["trust_remote_code"] = True
        records = load_dataset(str(dataset_name), name=dataset_config, **ds_kwargs)

    max_samples = data_cfg.get("max_samples")
    if max_samples is not None:
        max_samples = int(max_samples)

    encoded_examples: list[tuple[list[int], list[int]]] = []
    skipped_examples = 0
    for row in records:
        if max_samples is not None and len(encoded_examples) >= max_samples:
            break
        turns = extract_turns_from_record(row, data_cfg)
        if not turns:
            skipped_examples += 1
            continue
        encoded = encode_sft_example(tokenizer, turns, max_seq_len=sft_max_seq_len)
        if encoded is None:
            skipped_examples += 1
            continue
        encoded_examples.append(encoded)

    if not encoded_examples:
        raise RuntimeError("No valid SFT examples were encoded from dataset.")

    rng = random.Random(seed)
    indices = list(range(len(encoded_examples)))
    rng.shuffle(indices)

    val_ratio = float(data_cfg.get("val_ratio", 0.02))
    if val_ratio > 0.0 and len(encoded_examples) >= 2:
        n_val = min(len(encoded_examples) - 1, max(1, int(len(encoded_examples) * val_ratio)))
    else:
        n_val = 0

    val_examples = [encoded_examples[i] for i in indices[:n_val]]
    train_examples = [encoded_examples[i] for i in indices[n_val:]]

    micro_batch_size = int(train_cfg.get("micro_batch_size", 8))
    grad_accum_steps = int(train_cfg.get("grad_accum_steps", 4))
    num_workers = int(train_cfg.get("num_workers", 0))
    use_compile = bool(train_cfg.get("compile", False))

    collate_fn = make_sft_collate_fn(
        pad_token_id=pad_token_id,
        max_seq_len=sft_max_seq_len,
        pad_to_max=use_compile,
    )
    train_dataset = SFTDataset(train_examples)
    train_loader = DataLoader(
        train_dataset,
        batch_size=micro_batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=(len(train_dataset) >= micro_batch_size),
        collate_fn=collate_fn,
    )

    val_loader = None
    if val_examples:
        val_dataset = SFTDataset(val_examples)
        val_loader = DataLoader(
            val_dataset,
            batch_size=micro_batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            drop_last=False,
            collate_fn=collate_fn,
        )

    raw_model = SmallLM(model_cfg)
    grad_checkpointing = bool(train_cfg.get("grad_checkpointing", False))
    raw_model.set_gradient_checkpointing(grad_checkpointing)
    raw_model.load_state_dict(strip_orig_mod_prefix(init_ckpt["model_state_dict"]))
    raw_model.to(device)

    learning_rate = float(train_cfg.get("learning_rate", 5e-5))
    min_lr = float(train_cfg.get("min_lr", 5e-6))
    warmup_steps = int(train_cfg.get("warmup_steps", 50))
    weight_decay = float(train_cfg.get("weight_decay", 0.01))
    beta1 = float(train_cfg.get("beta1", 0.9))
    beta2 = float(train_cfg.get("beta2", 0.95))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    log_interval = int(train_cfg.get("log_interval", 10))
    eval_interval = int(train_cfg.get("eval_interval", 100))
    eval_steps = int(train_cfg.get("eval_steps", 20))
    sample_interval = int(train_cfg.get("sample_interval", 100))
    save_interval = int(train_cfg.get("save_interval", 200))
    keep_last = int(train_cfg.get("keep_last_checkpoints", 3))
    checkpoint_dir = Path(train_cfg.get("checkpoint_dir", "checkpoints/sft"))
    auto_resume = bool(train_cfg.get("auto_resume", True))

    if train_cfg.get("max_steps") is not None:
        max_steps = int(train_cfg["max_steps"])
    else:
        epochs = int(train_cfg.get("epochs", 3))
        steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum_steps))
        max_steps = epochs * steps_per_epoch

    optimizer = build_optimizer(
        raw_model,
        train_cfg=train_cfg,
        device_type=device.type,
    )
    scaler = _make_grad_scaler(device, amp_dtype)

    start_step = 0
    tokens_seen = 0
    if auto_resume:
        latest_sft_ckpt = find_latest_checkpoint(checkpoint_dir)
        if latest_sft_ckpt is not None:
            start_step, tokens_seen = load_checkpoint(
                latest_sft_ckpt,
                raw_model=raw_model,
                optimizer=optimizer,
                scaler=scaler,
                device=device,
            )
            print(
                f"[sft] Resumed SFT from {latest_sft_ckpt} at step={start_step}, "
                f"tokens_seen={tokens_seen:,}",
                flush=True,
            )
        else:
            print(f"[sft] Initialized weights from pretrained checkpoint: {resolved_init}", flush=True)
    else:
        print(f"[sft] Initialized weights from pretrained checkpoint: {resolved_init}", flush=True)

    model: torch.nn.Module = raw_model
    if use_compile:
        print("[sft] Compiling model with torch.compile...", flush=True)
        model = torch.compile(raw_model)

    save_cfg = dict(config)
    save_cfg["data"] = dict(data_cfg, tokenizer_name=tokenizer_name)

    total_params = raw_model.num_parameters(non_embedding=False)
    active_params = raw_model.num_active_parameters(non_embedding=False, include_mtp=False)
    active_tag = (
        f" | active={active_params:,} ({active_params / 1e6:.2f}M)"
        if model_cfg.use_moe
        else ""
    )
    print(
        f"[sft] device={device} | amp_dtype={amp_dtype} | params={total_params:,}{active_tag} | "
        f"train_examples={len(train_examples):,} | val_examples={len(val_examples):,} | "
        f"skipped={skipped_examples:,} | max_steps={max_steps:,}",
        flush=True,
    )

    model.train()
    train_iter = iter(train_loader)
    step = start_step
    last_loss = float("nan")
    last_val_loss = float("nan")
    saved_ckpt_path: Path | None = None
    last_saved_step = start_step if start_step > 0 else -1

    run_start_perf = time.perf_counter()
    window_start = run_start_perf
    window_tokens = 0
    window_steps = 0

    while step < max_steps:
        lr = get_lr(step, learning_rate, min_lr, warmup_steps, max_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr * float(group.get("lr_scale", 1.0))

        optimizer.zero_grad(set_to_none=True)
        raw_model.reset_moe_stats()
        loss_accum = 0.0
        step_tokens = 0

        for _ in range(grad_accum_steps):
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                x, y = next(train_iter)

            step_tokens += int(x.numel())
            x = x.to(device, non_blocking=(device.type == "cuda"))
            y = y.to(device, non_blocking=(device.type == "cuda"))

            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=use_amp,
            ):
                _, loss = model(x, y)
                if loss is None:
                    raise RuntimeError("Model returned None loss during SFT.")
                scaled_loss = loss / grad_accum_steps

            loss_accum += float(loss.detach().item()) / grad_accum_steps
            scaler.scale(scaled_loss).backward()

        scaler.unscale_(optimizer)
        if grad_clip > 0.0:
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), grad_clip)
            )
        else:
            grad_norm = 0.0

        scaler.step(optimizer)
        scaler.update()
        raw_model.update_expert_biases()

        step += 1
        tokens_seen += step_tokens
        window_tokens += step_tokens
        window_steps += 1
        last_loss = loss_accum

        if log_interval > 0 and (step % log_interval == 0 or step == max_steps):
            now_perf = time.perf_counter()
            elapsed = max(1e-6, now_perf - window_start)
            elapsed_total = max(0.0, now_perf - run_start_perf)
            steps_done_in_run = max(1, step - start_step)
            avg_sec_per_step = elapsed_total / steps_done_in_run
            eta_sec = max(0.0, (max_steps - step) * avg_sec_per_step)
            tok_per_sec = window_tokens / elapsed
            ms_per_step = (elapsed / window_steps) * 1000.0
            print(
                f"[sft] step {step:>6d}/{max_steps} | loss {last_loss:.4f} | "
                f"lr {lr:.2e} | grad_norm {grad_norm:.3f} | "
                f"{tok_per_sec:,.0f} tok/s | {ms_per_step:.1f} ms/step | "
                f"elapsed {format_duration(elapsed_total)} | eta {format_duration(eta_sec)}",
                flush=True,
            )
            append_metrics_jsonl(
                checkpoint_dir,
                {
                    "event": "sft_train",
                    "step": step,
                    "max_steps": max_steps,
                    "tokens_seen": tokens_seen,
                    "loss": last_loss,
                    "lr": lr,
                    "grad_norm": grad_norm,
                    "tok_per_sec": tok_per_sec,
                    "ms_per_step": ms_per_step,
                    "elapsed_sec": elapsed_total,
                    "eta_sec": eta_sec,
                },
            )
            window_start = now_perf
            window_tokens = 0
            window_steps = 0

        if val_loader is not None and eval_interval > 0 and (
            step % eval_interval == 0 or step == max_steps
        ):
            last_val_loss = evaluate(
                model,
                val_loader,
                device=device,
                amp_dtype=amp_dtype,
                use_amp=use_amp,
                eval_steps=eval_steps,
            )
            ppl = (
                math.exp(min(20.0, last_val_loss))
                if not math.isnan(last_val_loss)
                else float("nan")
            )
            elapsed_total = max(0.0, time.perf_counter() - run_start_perf)
            print(
                f"[sft eval] step {step:>6d} | val_loss {last_val_loss:.4f} | ppl {ppl:.2f} | "
                f"elapsed {format_duration(elapsed_total)}",
                flush=True,
            )
            append_metrics_jsonl(
                checkpoint_dir,
                {
                    "event": "sft_eval",
                    "step": step,
                    "max_steps": max_steps,
                    "tokens_seen": tokens_seen,
                    "val_loss": last_val_loss,
                    "ppl": ppl,
                    "elapsed_sec": elapsed_total,
                },
            )

        if sample_interval > 0 and (step % sample_interval == 0 or step == max_steps):
            run_sft_sample_generation(
                raw_model,
                tokenizer=tokenizer,
                sampling_cfg=sampling_cfg,
                device=device,
                amp_dtype=amp_dtype,
                use_amp=use_amp,
                step=step,
            )

        if save_interval > 0 and step % save_interval == 0:
            saved_ckpt_path = save_checkpoint(
                checkpoint_dir=checkpoint_dir,
                step=step,
                tokens_seen=tokens_seen,
                raw_model=raw_model,
                optimizer=optimizer,
                scaler=scaler,
                config=save_cfg,
                keep_last=keep_last,
            )
            last_saved_step = step
            print(f"[sft ckpt] Saved {saved_ckpt_path}", flush=True)

    if step > start_step and last_saved_step != step:
        saved_ckpt_path = save_checkpoint(
            checkpoint_dir=checkpoint_dir,
            step=step,
            tokens_seen=tokens_seen,
            raw_model=raw_model,
            optimizer=optimizer,
            scaler=scaler,
            config=save_cfg,
            keep_last=keep_last,
        )
        print(f"[sft ckpt] Saved final checkpoint {saved_ckpt_path}", flush=True)

    return {
        "start_step": start_step,
        "final_step": step,
        "tokens_seen": tokens_seen,
        "last_loss": last_loss,
        "val_loss": last_val_loss,
        "train_examples": len(train_examples),
        "val_examples": len(val_examples),
        "skipped_examples": skipped_examples,
        "checkpoint_path": str(saved_ckpt_path) if saved_ckpt_path else None,
        "num_parameters": total_params,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SFT on a pretrained SmallLM checkpoint.")
    parser.add_argument("--config", type=str, required=True, help="Path to SFT YAML config.")
    parser.add_argument(
        "--override",
        "-o",
        action="append",
        default=[],
        help="Override config values with section.key=value (repeatable).",
    )
    parser.add_argument("--init-from", type=str, default=None, help="Shortcut for sft.init_from.")
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=None,
        help="Shortcut for train.checkpoint_dir.",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        help="Shortcut for data.tokenizer_name.",
    )
    parser.add_argument("--device", type=str, default=None, help="Shortcut for train.device.")
    parser.add_argument("--dtype", type=str, default=None, help="Shortcut for train.dtype.")
    parser.add_argument("--max-steps", type=int, default=None, help="Shortcut for train.max_steps.")
    parser.add_argument("--epochs", type=int, default=None, help="Shortcut for train.epochs.")
    parser.add_argument("--seed", type=int, default=None, help="Shortcut for seed.")
    parser.add_argument(
        "--auto-resume",
        dest="auto_resume",
        action="store_true",
        default=None,
        help="Enable SFT auto-resume from checkpoint_dir.",
    )
    parser.add_argument(
        "--no-auto-resume",
        dest="auto_resume",
        action="store_false",
        help="Disable SFT auto-resume and start fresh from sft.init_from.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = load_yaml_config(args.config)

    overrides = list(args.override)
    if args.init_from is not None:
        overrides.append(f"sft.init_from={args.init_from}")
    if args.checkpoint_dir is not None:
        overrides.append(f"train.checkpoint_dir={args.checkpoint_dir}")
    if args.tokenizer is not None:
        overrides.append(f"data.tokenizer_name={args.tokenizer}")
    if args.device is not None:
        overrides.append(f"train.device={args.device}")
    if args.dtype is not None:
        overrides.append(f"train.dtype={args.dtype}")
    if args.max_steps is not None:
        overrides.append(f"train.max_steps={args.max_steps}")
    if args.epochs is not None:
        overrides.append(f"train.epochs={args.epochs}")
    if args.seed is not None:
        overrides.append(f"seed={args.seed}")
    if args.auto_resume is not None:
        overrides.append(f"train.auto_resume={'true' if args.auto_resume else 'false'}")

    if overrides:
        config = apply_overrides(config, overrides)

    sft_train(config)


if __name__ == "__main__":
    main()
