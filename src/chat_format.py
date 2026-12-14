from __future__ import annotations

import inspect
from typing import Any

BOS_TOKEN = "<|bos|>"
EOS_TOKEN = "<|eos|>"
PAD_TOKEN = "<|pad|>"
USER_TOKEN = "<|user|>"
ASSISTANT_TOKEN = "<|assistant|>"

SPECIAL_TOKENS = [BOS_TOKEN, EOS_TOKEN, PAD_TOKEN, USER_TOKEN, ASSISTANT_TOKEN]
IGNORE_INDEX = -100


def _resolve_token_id(
    tokenizer: Any,
    token: str,
    required: bool = False,
) -> int | None:
    tid: int | None = None
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        candidate = tokenizer.convert_tokens_to_ids(token)
        if isinstance(candidate, int) and candidate >= 0:
            unk_id = getattr(tokenizer, "unk_token_id", None)
            unk_tok = getattr(tokenizer, "unk_token", None)
            if not (unk_id is not None and candidate == unk_id and token != unk_tok):
                tid = candidate
    if required and tid is None:
        raise ValueError(
            f"Required special token '{token}' was not found in tokenizer vocabulary."
        )
    return int(tid) if tid is not None else None


def get_special_token_ids(tokenizer: Any) -> dict[str, int]:
    """Resolve special token IDs required for Japanese pretraining, SFT, and chat."""
    eos_id = _resolve_token_id(tokenizer, EOS_TOKEN, required=False)
    if eos_id is None:
        fallback_eos = getattr(tokenizer, "eos_token_id", None)
        if fallback_eos is None:
            raise ValueError(
                f"Required special token '{EOS_TOKEN}' (or eos_token_id) not found."
            )
        eos_id = int(fallback_eos)

    user_id = _resolve_token_id(tokenizer, USER_TOKEN, required=True)
    assistant_id = _resolve_token_id(tokenizer, ASSISTANT_TOKEN, required=True)

    bos_id = _resolve_token_id(tokenizer, BOS_TOKEN, required=False)
    if bos_id is None:
        fallback_bos = getattr(tokenizer, "bos_token_id", None)
        bos_id = int(fallback_bos) if fallback_bos is not None else eos_id

    pad_id = _resolve_token_id(tokenizer, PAD_TOKEN, required=False)
    if pad_id is None:
        fallback_pad = getattr(tokenizer, "pad_token_id", None)
        pad_id = int(fallback_pad) if fallback_pad is not None else eos_id

    assert user_id is not None and assistant_id is not None
    return {
        "bos_id": bos_id,
        "eos_id": eos_id,
        "pad_id": pad_id,
        "user_id": user_id,
        "assistant_id": assistant_id,
    }


def encode_no_special(tokenizer: Any, text: str) -> list[int]:
    """Encode text without injecting automatic BOS/EOS tokens."""
    encode_fn = tokenizer.encode
    try:
        sig = inspect.signature(encode_fn)
        supports_add_special = "add_special_tokens" in sig.parameters
    except (TypeError, ValueError):
        supports_add_special = False

    if supports_add_special:
        ids = encode_fn(text, add_special_tokens=False)
    else:
        ids = encode_fn(text)
    return [int(t) for t in ids]


def format_user_message(instruction: str, input_text: str | None = None) -> str:
    """Combine instruction and optional input into a clean user prompt string."""
    inst = instruction.strip() if isinstance(instruction, str) else ""
    inp = input_text.strip() if isinstance(input_text, str) else ""
    if inst and inp:
        return f"{inst}\n\n{inp}"
    return inst or inp


def encode_sft_example(
    tokenizer: Any,
    turns: list[tuple[str, str]],
    max_seq_len: int,
) -> tuple[list[int], list[int]] | None:
    """Encode multi-turn or single-turn chat into causal (input_ids, targets) with prompt masking.

    Format: <|user|>user_text<|eos|><|assistant|>assistant_text<|eos|>...
    Only assistant response tokens and the trailing <|eos|> contribute to the loss;
    all user tokens and <|assistant|> delimiter tokens are masked with IGNORE_INDEX (-100).
    """
    if max_seq_len <= 0:
        raise ValueError(f"max_seq_len must be positive, got {max_seq_len}")
    if not turns:
        return None

    ids = get_special_token_ids(tokenizer)
    user_id = ids["user_id"]
    assistant_id = ids["assistant_id"]
    eos_id = ids["eos_id"]

    full_ids: list[int] = []
    full_labels: list[int] = []

    for user_text, assistant_text in turns:
        u_ids = encode_no_special(tokenizer, user_text)
        a_ids = encode_no_special(tokenizer, assistant_text)

        user_segment = [user_id, *u_ids, eos_id]
        full_ids.extend(user_segment)
        full_labels.extend([IGNORE_INDEX] * len(user_segment))

        assistant_segment = [assistant_id, *a_ids, eos_id]
        full_ids.extend(assistant_segment)
        full_labels.append(IGNORE_INDEX)
        full_labels.extend(a_ids)
        full_labels.append(eos_id)

    full_ids = full_ids[: max_seq_len + 1]
    full_labels = full_labels[: max_seq_len + 1]

    if len(full_ids) < 2:
        return None

    input_ids = full_ids[:-1]
    targets = full_labels[1:]

    if not any(label != IGNORE_INDEX for label in targets):
        return None

    return input_ids, targets


def build_chat_prompt_ids(
    tokenizer: Any,
    history: list[tuple[str, str]],
    user_message: str,
    max_prompt_tokens: int | None = None,
) -> list[int]:
    """Encode conversation history and current user message ending with <|assistant|>."""
    ids = get_special_token_ids(tokenizer)
    user_id = ids["user_id"]
    assistant_id = ids["assistant_id"]
    eos_id = ids["eos_id"]

    history_segments: list[list[int]] = []
    for past_user, past_assistant in history:
        u_ids = encode_no_special(tokenizer, past_user)
        a_ids = encode_no_special(tokenizer, past_assistant)
        history_segments.append(
            [user_id, *u_ids, eos_id, assistant_id, *a_ids, eos_id]
        )

    cur_u_ids = encode_no_special(tokenizer, user_message)

    if max_prompt_tokens is not None:
        if max_prompt_tokens < 3:
            raise ValueError(
                f"max_prompt_tokens must be at least 3, got {max_prompt_tokens}"
            )
        while history_segments and (
            sum(len(seg) for seg in history_segments) + len(cur_u_ids) + 3
            > max_prompt_tokens
        ):
            history_segments.pop(0)

        if len(cur_u_ids) + 3 > max_prompt_tokens:
            keep = max_prompt_tokens - 3
            cur_u_ids = cur_u_ids[-keep:] if keep > 0 else []

    prompt_ids: list[int] = []
    for seg in history_segments:
        prompt_ids.extend(seg)
    prompt_ids.extend([user_id, *cur_u_ids, eos_id, assistant_id])
    return prompt_ids
