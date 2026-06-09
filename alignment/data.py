"""Preference dataset utilities: chat-formatting, tokenisation, and collation."""

import torch
from transformers import PreTrainedTokenizerBase

from sft.data import pad  # reuse the existing pad utility


# ---------------------------------------------------------------------------
# Chat-template formatting
# ---------------------------------------------------------------------------


def apply_chat_template(
    example: dict[str, str],
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, str]:
    """Convert a raw preference triple into chat-formatted strings.

    The input *example* must have keys ``"prompt"``, ``"chosen"``, and
    ``"rejected"``.

    The output contains:

    * ``"prompt"`` — the user message + generation prompt.
    * ``"chosen"`` — the **assistant response only** for the chosen
      completion (the prompt prefix is stripped).
    * ``"rejected"`` — the **assistant response only** for the rejected
      completion.

    Args:
        example: Raw dataset row.
        tokenizer: HF tokenizer with a chat template.

    Returns:
        Dict with ``"prompt"``, ``"chosen"``, ``"rejected"`` strings.
    """
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": example["prompt"]}],
        tokenize=False,
        add_generation_prompt=True,
    )

    chosen = tokenizer.apply_chat_template(
        [
            {"role": "user", "content": example["prompt"]},
            {"role": "assistant", "content": example["chosen"]},
        ],
        tokenize=False,
    )[len(prompt):]

    rejected = tokenizer.apply_chat_template(
        [
            {"role": "user", "content": example["prompt"]},
            {"role": "assistant", "content": example["rejected"]},
        ],
        tokenize=False,
    )[len(prompt):]

    return {
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
    }


# ---------------------------------------------------------------------------
# Tokenisation
# ---------------------------------------------------------------------------


def tokenize_row(
    example: dict[str, str],
    tokenizer: PreTrainedTokenizerBase,
    max_prompt_length: int = 512,
    max_completion_length: int | None = None,
) -> dict[str, list[int]]:
    """Tokenise a chat-formatted preference row.

    The prompt is **left-truncated** (keeps the *last*
    ``max_prompt_length`` tokens) so that the model sees the end of the
    conversation context.  Completions are **right-truncated** (keeps the
    *first* ``max_completion_length`` tokens).

    Args:
        example: Dict with ``"prompt"``, ``"chosen"``, ``"rejected"``
            string keys.
        tokenizer: HF tokenizer.
        max_prompt_length: Max tokens for the prompt (keeps the last N).
        max_completion_length: Max tokens for chosen/rejected (keeps the
            first N).  ``None`` = no truncation.

    Returns:
        Dict with ``"prompt_input_ids"``, ``"chosen_input_ids"``,
        ``"rejected_input_ids"``.
    """
    prompt_input_ids = tokenizer(example["prompt"])["input_ids"][-max_prompt_length:]

    chosen_input_ids = tokenizer(
        example["chosen"],
        max_length=max_completion_length,
        truncation=True,
    )["input_ids"]

    rejected_input_ids = tokenizer(
        example["rejected"],
        max_length=max_completion_length,
        truncation=True,
    )["input_ids"]

    return {
        "prompt_input_ids": prompt_input_ids,
        "chosen_input_ids": chosen_input_ids,
        "rejected_input_ids": rejected_input_ids,
    }


# ---------------------------------------------------------------------------
# Collation
# ---------------------------------------------------------------------------


def pad_collate_fn(
    batch: list[dict[str, torch.Tensor]],
    pad_token_id: int,
) -> dict[str, torch.Tensor]:
    """Collate a batch of tokenised preference triples with padding.

    * Prompts are **left-padded** (standard for decoder-only generation).
    * Chosen and rejected responses are **right-padded**.
    * Attention masks (1 for real tokens, 0 for padding) are created for
      each field.

    Args:
        batch: List of dicts with ``"prompt_input_ids"``,
            ``"chosen_input_ids"``, ``"rejected_input_ids"`` tensors.
        pad_token_id: Token ID used for padding.

    Returns:
        Dict with ``"prompt_input_ids"``, ``"prompt_attn_mask"``,
        ``"chosen_input_ids"``, ``"chosen_attn_mask"``,
        ``"rejected_input_ids"``, ``"rejected_attn_mask"``.
    """
    prompt_ids = [s["prompt_input_ids"] for s in batch]
    chosen_ids = [s["chosen_input_ids"] for s in batch]
    rejected_ids = [s["rejected_input_ids"] for s in batch]

    prompt_mask = [torch.ones_like(t) for t in prompt_ids]
    chosen_mask = [torch.ones_like(t) for t in chosen_ids]
    rejected_mask = [torch.ones_like(t) for t in rejected_ids]

    return {
        "prompt_input_ids": pad(prompt_ids, padding_value=pad_token_id, padding_side="left"),
        "prompt_attn_mask": pad(prompt_mask, padding_value=0, padding_side="left"),
        "chosen_input_ids": pad(chosen_ids, padding_value=pad_token_id, padding_side="right"),
        "chosen_attn_mask": pad(chosen_mask, padding_value=0, padding_side="right"),
        "rejected_input_ids": pad(rejected_ids, padding_value=pad_token_id, padding_side="right"),
        "rejected_attn_mask": pad(rejected_mask, padding_value=0, padding_side="right"),
    }
