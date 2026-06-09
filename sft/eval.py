"""SFT evaluation: sentiment post-processing and Macro F1 evaluation."""

import re

import torch
from tqdm.auto import tqdm

from .data import pad


# ---------------------------------------------------------------------------
# Post-processing helpers
# ---------------------------------------------------------------------------


def postprocess_sentiment(
    output_text: str,
    labels: tuple[str, ...] = ("negative", "neutral", "positive"),
) -> str:
    """Extract a sentiment label from the model's generated text.

    Splits on the word ``"assistant"`` and searches the remaining text
    for one of the given *labels* (case-insensitive).

    Args:
        output_text: Raw generated text (may include chat template tokens).
        labels: Allowed output labels.

    Returns:
        The matched label in lowercase, or an empty string.
    """
    parts = output_text.split("assistant", 1)
    text_to_process = parts[1] if len(parts) > 1 else output_text

    match = re.search(
        rf"\b({'|'.join(labels)})\b", text_to_process, re.IGNORECASE
    )
    return match.group(1).lower() if match else ""


def improved_postprocess_sentiment(
    output_text: str,
    labels: tuple[str, ...] = ("negative", "neutral", "positive"),
) -> str:
    """A more robust version of :func:`postprocess_sentiment`.

    Handles non-standard formatting, punctuation, and multiple assistant
    turns by taking the **last** assistant segment.

    Args:
        output_text: Raw generated text.
        labels: Allowed output labels.

    Returns:
        The matched label in lowercase, or an empty string.
    """
    segments = re.split(r"\bassistant\b[:\s]*", output_text, flags=re.IGNORECASE)
    text_to_process = segments[-1] if len(segments) > 1 else output_text
    cleaned_text = re.sub(r"[^\w\s]", " ", text_to_process)

    match = re.search(
        rf"\b({'|'.join(labels)})\b", cleaned_text, flags=re.IGNORECASE
    )
    return match.group(1).lower() if match else ""


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


@torch.inference_mode()
def eval(
    model,
    dataset,
    tokenizer,
    *,
    device: str | None = None,
    batch_size: int = 100,
    max_new_tokens: int = 16,
    label_names: tuple[str, ...] = ("negative", "neutral", "positive"),
    postprocess_fn=improved_postprocess_sentiment,
):
    """Evaluate a model on a classification-style dataset via Macro F1.

    The model generates text for each example; the generated text is
    post-processed to extract a predicted label, which is compared
    against the ground-truth ``"str_label"`` field.

    Args:
        model: A HuggingFace ``PreTrainedModel`` (or any model with a
            ``generate(input_ids, ...) -> Tensor`` method).
        dataset: An iterable of dicts, each with keys ``"input_ids"``
            (token IDs) and ``"str_label"`` (ground-truth label string).
        tokenizer: Tokenizer for decoding generated output.
        device: Device to run on (auto-detected if ``None``).
        batch_size: Number of examples per generation batch.
        max_new_tokens: Max tokens to generate per example.
        label_names: Tuple of valid label strings.
        postprocess_fn: Function that maps generated text → label string.

    Returns:
        Macro F1 score (``float``).
    """
    if device is None:
        device = next(model.parameters()).device

    try:
        from sklearn.metrics import f1_score
    except ImportError:
        raise ImportError(
            "sklearn is required for evaluation. Install it with: pip install scikit-learn"
        )

    name2idx = {v: k for k, v in enumerate(label_names)}
    name2idx[""] = len(name2idx)  # unknown predictions
    ground_truth: list[int] = []
    predicted: list[int] = []

    for examples in tqdm(dataset.batch(batch_size), desc="Evaluating"):
        input_ids = pad(
            [torch.tensor(ids) for ids in examples["input_ids"]],
            padding_value=tokenizer.pad_token_id,
            padding_side="left",
        ).to(device)
        attention_mask = pad(
            [torch.ones(len(ids)) for ids in examples["input_ids"]],
            padding_value=0,
            padding_side="left",
        ).to(device)

        output_ids = model.generate(
            input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
        )
        # Strip the prompt portion
        generated_ids = output_ids[:, input_ids.shape[1]:]
        texts = tokenizer.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )

        for i in range(len(examples["str_label"])):
            pred_label = postprocess_fn(texts[i], labels=label_names)
            ground_truth.append(name2idx[examples["str_label"][i]])
            predicted.append(name2idx[pred_label])

    return f1_score(
        ground_truth,
        predicted,
        labels=list(name2idx.values()),
        average="macro",
        zero_division=0.0,
    )
