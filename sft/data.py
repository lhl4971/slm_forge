"""SFT data processing: prompt formatting, tokenisation, and collation."""

import torch


# ---------------------------------------------------------------------------
# Padding helper (used by both data and eval modules)
# ---------------------------------------------------------------------------


def pad(
    tensors: list[torch.Tensor],
    padding_value: int = 0,
    padding_side: str = "left",
) -> torch.Tensor:
    """Pad a list of tensors to the same length along the leading dimension.

    Args:
        tensors: List of 1-D (or N-D) tensors.
        padding_value: Value inserted for padding.
        padding_side: ``"left"`` or ``"right"``.

    Returns:
        A ``[len(tensors), max_len, ...]`` tensor.
    """
    max_length = max(t.size(0) for t in tensors)
    trailing_dims = tensors[0].size()[1:]
    padded = torch.full(
        (len(tensors), max_length) + trailing_dims,
        padding_value,
        device=tensors[0].device,
    )

    for i, t in enumerate(tensors):
        L = len(t)
        if padding_side == "right":
            padded[i, :L] = t
        else:  # left
            padded[i, -L:] = t

    return padded


# ---------------------------------------------------------------------------
# Dataset formatting (tweet_eval sentiment example)
# ---------------------------------------------------------------------------


def process_example(
    example: dict,
    *,
    tokenizer,
    system_prompt: str = (
        "You are a tweet sentiment classifier. "
        "For each tweet input, analyze its sentiment and output "
        'exactly one word: "negative", "neutral", or "positive". '
        "Do not include any extra text."
    ),
) -> dict:
    """Build a chat-style prompt from a ``tweet_eval`` row.

    The resulting dict gains two keys:

    * ``"prompt"`` — the system + user turn (for generation).
    * ``"full_prompt"`` — the system + user + assistant turn (for training).

    Args:
        example: A dict with ``"text"`` (input tweet) and ``"str_label"``
            (ground-truth sentiment).
        tokenizer: A HuggingFace ``AutoTokenizer`` with a chat template.
        system_prompt: System instruction for the task.

    Returns:
        The example dict with added ``"prompt"`` and ``"full_prompt"`` keys.
    """
    prompt = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": example["text"]},
    ]
    full_prompt = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": example["text"]},
        {"role": "assistant", "content": example["str_label"]},
    ]

    return {
        "prompt": tokenizer.apply_chat_template(
            prompt, tokenize=False, add_generation_prompt=True
        ),
        "full_prompt": tokenizer.apply_chat_template(
            full_prompt, tokenize=False
        ),
    }


def tokenization(
    example: dict,
    *,
    tokenizer,
    max_length: int = 1024,
) -> dict:
    """Tokenise ``"prompt"`` and ``"full_prompt"`` fields.

    Adds ``"input_ids"`` (prompt only) and ``"full_input_ids"`` (prompt +
    response) to the example dict.

    The **prompt** is truncated to ``max_length``.  The **full prompt**
    uses ``max_length + 100`` so that short response tokens (e.g.
    sentiment labels) are not truncated away.  Truncation still applies —
    just with extra headroom.

    Args:
        example: Dict with ``"prompt"`` and ``"full_prompt"`` string keys.
        tokenizer: A HuggingFace ``AutoTokenizer``.
        max_length: Maximum sequence length for the prompt (truncation).
            The full prompt is truncated to ``max_length + 100``.

    Returns:
        The example dict with added token-id lists.
    """
    input_ids = tokenizer(
        example["prompt"], max_length=max_length, truncation=True
    )["input_ids"]
    full_input_ids = tokenizer(
        example["full_prompt"], max_length=max_length + 100, truncation=True
    )["input_ids"]
    return {
        "input_ids": input_ids,
        "full_input_ids": full_input_ids,
    }


# ---------------------------------------------------------------------------
# Collation
# ---------------------------------------------------------------------------


def pad_collate_fn(
    batch: list[dict],
    pad_token_id: int,
) -> dict[str, torch.Tensor]:
    """Collate and pad a batch of SFT examples.

    Each batch element is expected to have:

    * ``"input_ids"`` — token IDs for the prompt **only**.
    * ``"full_input_ids"`` — token IDs for the **full** prompt+response.

    The function left-pads the full sequences, uses them as
    ``input_ids``, and constructs ``labels`` by masking the prompt
    portion with ``-100`` (loss computed only on response tokens).

    Unlike the HW3 original, the prompt/response boundary is determined
    **per-example** by comparing original ``input_ids`` and
    ``full_input_ids`` lengths — this handles truncation where prompt
    and full lengths end up equal.

    Args:
        batch: List of example dicts.
        pad_token_id: Token ID used for padding.

    Returns:
        A dict with ``"input_ids"``, ``"attention_mask"``, and ``"labels"``
        tensors.
    """
    # 1. Convert to tensors, record original lengths
    prompt_ids = [torch.tensor(s["input_ids"]) for s in batch]
    full_ids = [torch.tensor(s["full_input_ids"]) for s in batch]
    prompt_lens = [len(p) for p in prompt_ids]
    full_lens = [len(f) for f in full_ids]

    # 2. Left-pad the full sequence to use as model input
    input_ids = pad(full_ids, padding_value=pad_token_id, padding_side="left")
    attention_mask = pad(
        [torch.ones(len(f)) for f in full_ids],
        padding_value=0,
        padding_side="left",
    )
    batch_size, max_len = input_ids.shape

    # 3. Build labels: per-example, mask prompt portion with -100
    labels = input_ids.clone()
    for i in range(batch_size):
        # In a left-padded sequence of length max_len, the actual
        # full sequence occupies positions [max_len - full_lens[i], max_len).
        # The prompt occupies the first prompt_lens[i] of those positions.
        seq_start = max_len - full_lens[i]
        prompt_end = seq_start + prompt_lens[i]
        labels[i, :prompt_end] = -100

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }
