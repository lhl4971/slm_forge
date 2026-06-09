"""SFT training loop."""

import torch
from tqdm.auto import tqdm

from .eval import eval as sft_eval


def train_model(
    model,
    optimizer: torch.optim.Optimizer,
    train_dataloader,
    val_dataset,
    tokenizer,
    num_epochs: int = 1,
    device: str | None = None,
):
    """Run a supervised fine-tuning loop.

    The model is expected to accept ``input_ids``, ``attention_mask``,
    and ``labels`` keyword arguments and return an object with a
    ``.loss`` attribute (standard HuggingFace-style).

    After each epoch, the model is evaluated on *val_dataset* via
    :func:`sft.eval.eval` and the Macro F1 is reported.

    Args:
        model: The model to train (HF-style, with ``.device``).
        optimizer: PyTorch optimiser (typically ``AdamW``).
        train_dataloader: DataLoader yielding dicts with ``"input_ids"``,
            ``"attention_mask"``, and ``"labels"``.
        val_dataset: Validation dataset (iterable of dicts with
            ``"input_ids"`` and ``"str_label"``).
        tokenizer: Tokenizer for evaluation decoding.
        num_epochs: Number of full passes over the training data.
        device: Device to run on (auto-detected if ``None``).

    Returns:
        The trained model.
    """
    if device is None:
        device = model.device

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        pbar = tqdm(train_dataloader, desc=f"Epoch {epoch + 1}")
        for step, batch in enumerate(pbar):
            batch = {
                k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }

            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()

            running_loss += loss.item()
            if step % 50 == 0 and step > 0:
                avg_loss = running_loss / 50
                pbar.set_postfix(loss=f"{avg_loss:.4f}")
                running_loss = 0.0

        val_f1 = sft_eval(
            model,
            val_dataset,
            tokenizer,
            device=device,
        )
        print(f"Epoch {epoch + 1} | Validation Macro F1: {val_f1:.4f}")

    return model
