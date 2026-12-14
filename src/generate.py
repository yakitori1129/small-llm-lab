from __future__ import annotations

import argparse
import inspect
import sys
from pathlib import Path
from typing import Any

import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config import find_latest_checkpoint
from src.model import ModelConfig, SmallLM
from src.train import resolve_device_and_dtype, set_seed, strip_orig_mod_prefix


def load_model_from_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[SmallLM, dict[str, Any]]:
    """Load SmallLM weights and checkpoint metadata from a file or checkpoint dir."""
    resolved = find_latest_checkpoint(checkpoint_path)
    if resolved is None:
        raise FileNotFoundError(f"No checkpoint found at: {checkpoint_path}")

    ckpt = torch.load(resolved, map_location=device, weights_only=False)
    model_cfg = ModelConfig.from_dict(ckpt["model_config"])
    model = SmallLM(model_cfg)
    model.load_state_dict(strip_orig_mod_prefix(ckpt["model_state_dict"]))
    model.to(device)
    model.eval()
    return model, ckpt


def _encode_text(tokenizer: Any, text: str) -> list[int]:
    encode_fn = tokenizer.encode
    try:
        sig = inspect.signature(encode_fn)
        if "add_special_tokens" in sig.parameters:
            ids = list(encode_fn(text, add_special_tokens=False))
        else:
            ids = list(encode_fn(text))
    except (TypeError, ValueError):
        ids = list(encode_fn(text))

    if not ids:
        eos_id = getattr(tokenizer, "eos_token_id", None)
        ids = [int(eos_id) if eos_id is not None else 0]
    return [int(i) for i in ids]


@torch.no_grad()
def generate_text(
    model: SmallLM,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int = 100,
    temperature: float = 0.8,
    top_k: int | None = 50,
    top_p: float | None = 0.95,
    device: torch.device | None = None,
    amp_dtype: torch.dtype = torch.float32,
    use_amp: bool = False,
) -> str:
    """Generate text from a prompt using a loaded SmallLM and tokenizer."""
    target_device = device or next(model.parameters()).device
    prompt_ids = _encode_text(tokenizer, prompt)
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=target_device)
    eos_token_id = getattr(tokenizer, "eos_token_id", None)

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
            eos_token_id=eos_token_id,
        )

    return str(tokenizer.decode(output_ids[0].tolist(), skip_special_tokens=True))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate text from a SmallLM checkpoint.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to checkpoint .pt file or checkpoint directory (auto-picks latest).",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Once upon a time,",
        help="Input prompt text.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Start an interactive prompt loop.",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        help="Hugging Face tokenizer name (defaults to checkpoint config).",
    )
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.95)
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
        ckpt_cfg = ckpt.get("config", {})
        tokenizer_name = ckpt_cfg.get("data", {}).get("tokenizer_name")
    if not tokenizer_name:
        raise ValueError(
            "Tokenizer could not be inferred from checkpoint; pass --tokenizer explicitly."
        )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_name))
    top_k = args.top_k if args.top_k > 0 else None
    top_p = args.top_p if 0.0 < args.top_p < 1.0 else None

    if args.interactive:
        print(
            f"[generate] Loaded step={ckpt.get('step', '?')} on {device}. "
            "Type a prompt (empty line or Ctrl+C to exit)."
        )
        while True:
            try:
                user_prompt = input("\nPrompt> ")
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_prompt.strip():
                continue
            output = generate_text(
                model,
                tokenizer=tokenizer,
                prompt=user_prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=top_k,
                top_p=top_p,
                device=device,
                amp_dtype=amp_dtype,
                use_amp=use_amp,
            )
            print(output)
    else:
        output = generate_text(
            model,
            tokenizer=tokenizer,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=top_k,
            top_p=top_p,
            device=device,
            amp_dtype=amp_dtype,
            use_amp=use_amp,
        )
        print(output)


if __name__ == "__main__":
    main()
