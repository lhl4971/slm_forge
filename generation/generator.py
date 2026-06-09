"""Standalone text generation with top-k and top-p (nucleus) filtering."""

import torch
import torch.nn.functional as F
from torch import Tensor


# ----- helpers --------------------------------------------------------------


def _apply_top_p(logits: Tensor, p: float) -> Tensor:
    """Nucleus (top-p) filtering: keep the smallest set of tokens whose
    cumulative probability exceeds *p* and zero out the rest.

    Args:
        logits: Raw logits ``[batch, vocab]``.
        p: Cumulative probability threshold (``0 < p ≤ 1``).

    Returns:
        Filtered logits (renormalised after masking).
    """
    probs = F.softmax(logits, dim=-1)
    sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
    cumsum = sorted_probs.cumsum(dim=-1)

    # Keep tokens where cumulative sum < p; always keep at least one.
    remove = cumsum - sorted_probs > p  # shift by one so the first token is kept
    remove = remove.to(logits.device)

    # Scatter back to original indices
    mask = torch.zeros_like(logits, dtype=torch.bool)
    mask.scatter_(dim=-1, index=sorted_indices, src=remove)
    logits = logits.masked_fill(mask, float("-inf"))
    return logits


# ----- high-level API --------------------------------------------------------


@torch.inference_mode()
def generate(
    model,
    idx: Tensor,
    max_new_tokens: int,
    eos_token_id: int | None = None,
    temperature: float = 1.0,
    do_sample: bool = True,
    top_k: int | None = None,
    top_p: float | None = None,
) -> Tensor:
    """Autoregressive completion with optional top-k / top-p filtering.

    Args:
        model: A model with ``forward(input_ids) → logits``.
        idx: Conditioning token ids ``[1, seq_len]``.
        max_new_tokens: Maximum number of tokens to generate.
        eos_token_id: If set, generation stops when this token is produced.
        temperature: Softmax temperature (clamped to ``≥ 1e-9``).
        do_sample: If ``True``, sample from the distribution; otherwise
            greedy (argmax).
        top_k: If set, only the *k* most probable logits survive (before
            softmax).
        top_p: If set, nucleus filtering keeps the smallest set of tokens
            whose cumulative probability exceeds *p* (after top-k).

    Returns:
        Completed sequence ``[1, out_len]``.
    """
    temperature = max(temperature, 1e-9)
    max_seq_len = getattr(model, "max_seq_len", 2048)

    for _ in range(max_new_tokens):
        # Truncate to model's context window
        idx_cond = (
            idx if idx.shape[1] <= max_seq_len else idx[:, -max_seq_len:]
        )

        logits = model(idx_cond)
        logits = logits[:, -1, :] / temperature

        # Top-k
        if top_k is not None:
            top_k_vals, _ = torch.topk(logits, top_k, dim=-1)
            logits[logits < top_k_vals[:, -1:]] = float("-inf")

        # Top-p (nucleus)
        if top_p is not None:
            logits = _apply_top_p(logits, top_p)

        probs = F.softmax(logits, dim=-1)

        if do_sample:
            idx_next = torch.multinomial(probs, num_samples=1)
        else:
            idx_next = torch.argmax(probs, dim=-1, keepdim=True)

        idx = torch.cat((idx, idx_next), dim=1)

        if eos_token_id is not None and idx_next.item() == eos_token_id:
            break

    return idx


# ----- text-level convenience wrapper ----------------------------------------


class Generator:
    """High-level text generator that wraps a model and tokeniser.

    Usage::

        gen = Generator(model, tokenizer)
        out = gen("The meaning of life is", max_new_tokens=50, top_p=0.9)
        print(out)
    """

    def __init__(self, model, tokenizer, device: str | None = None):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device or next(model.parameters()).device

    @torch.inference_mode()
    def __call__(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        do_sample: bool = True,
        top_k: int | None = None,
        top_p: float | None = None,
    ) -> str:
        """Generate text from a string prompt.

        Args:
            prompt: Input text.
            max_new_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.
            do_sample: Sample vs greedy.
            top_k: Top-k filtering.
            top_p: Nucleus filtering.

        Returns:
            Generated text (input prompt + completion, decoded).
        """
        input_ids = torch.tensor(
            self.tokenizer.encode(prompt, add_eos_token=False),
            device=self.device,
        )[None, :]

        output_ids = generate(
            self.model,
            input_ids,
            max_new_tokens=max_new_tokens,
            eos_token_id=self.tokenizer.eos_token_id,
            temperature=temperature,
            do_sample=do_sample,
            top_k=top_k,
            top_p=top_p,
        )

        return self.tokenizer.decode(output_ids[0].tolist())
