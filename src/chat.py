from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.chat_format import build_chat_prompt_ids, get_special_token_ids
from src.generate import load_model_from_checkpoint
from src.model import SmallLM
from src.train import resolve_device_and_dtype, set_seed


@torch.no_grad()
def generate_reply(
    model: SmallLM,
    tokenizer: Any,
    user_message: str,
    history: list[tuple[str, str]] | None = None,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_k: int | None = 40,
    top_p: float | None = 0.9,
    device: torch.device | None = None,
    amp_dtype: torch.dtype = torch.float32,
    use_amp: bool = False,
) -> str:
    """Generate a single assistant reply for a user message and optional history."""
    target_device = device or next(model.parameters()).device
    special_ids = get_special_token_ids(tokenizer)
    eos_id = special_ids["eos_id"]
    user_id = special_ids["user_id"]

    max_prompt_tokens = max(3, model.config.max_seq_len - 1)
    prompt_ids = build_chat_prompt_ids(
        tokenizer,
        history=history or [],
        user_message=user_message,
        max_prompt_tokens=max_prompt_tokens,
    )
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=target_device)

    with torch.amp.autocast(
        device_type=target_device.type,
        dtype=amp_dtype,
        enabled=use_amp,
    ):
        output_ids = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            eos_token_id=eos_id,
        )

    gen_tokens = output_ids[0, len(prompt_ids) :].tolist()
    reply_tokens: list[int] = []
    for tid in gen_tokens:
        if tid in (eos_id, user_id):
            break
        reply_tokens.append(tid)
    return str(tokenizer.decode(reply_tokens, skip_special_tokens=True)).strip()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive Japanese chat CLI for SFT SmallLM.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to SFT checkpoint .pt file or checkpoint directory.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Run single-turn generation and exit instead of interactive REPL.",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        help="Tokenizer directory/name (defaults to checkpoint config).",
    )
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-history", type=int, default=6)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dtype", type=str, default="bf16")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    set_seed(args.seed)
    device, amp_dtype, use_amp = resolve_device_and_dtype(args.device, args.dtype)

    model, ckpt = load_model_from_checkpoint(args.checkpoint, device=device)

    tokenizer_name = args.tokenizer
    if tokenizer_name is None:
        tokenizer_name = ckpt.get("config", {}).get("data", {}).get("tokenizer_name")
    if not tokenizer_name:
        raise ValueError(
            "Tokenizer could not be inferred from checkpoint; pass --tokenizer explicitly."
        )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_name))
    top_k = args.top_k if args.top_k > 0 else None
    top_p = args.top_p if 0.0 < args.top_p < 1.0 else None

    if args.prompt is not None:
        reply = generate_reply(
            model,
            tokenizer=tokenizer,
            user_message=args.prompt,
            history=[],
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=top_k,
            top_p=top_p,
            device=device,
            amp_dtype=amp_dtype,
            use_amp=use_amp,
        )
        print(reply)
        return

    history: list[tuple[str, str]] = []
    print(
        f"[chat] Loaded checkpoint step={ckpt.get('step', '?')} on {device}. "
        "コマンド: /reset (履歴消去), /exit (終了)"
    )
    while True:
        try:
            user_message = input("\nUser> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not user_message:
            continue
        if user_message in ("/exit", "/quit", "exit", "quit"):
            break
        if user_message in ("/reset", "/clear"):
            history.clear()
            print("[chat] 会話履歴をリセットしました。")
            continue

        reply = generate_reply(
            model,
            tokenizer=tokenizer,
            user_message=user_message,
            history=history,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=top_k,
            top_p=top_p,
            device=device,
            amp_dtype=amp_dtype,
            use_amp=use_amp,
        )
        print(f"Assistant> {reply}")
        history.append((user_message, reply))
        if args.max_history > 0 and len(history) > args.max_history:
            history = history[-args.max_history :]


if __name__ == "__main__":
    main()
