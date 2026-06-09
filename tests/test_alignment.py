"""Tests for alignment.data — preference dataset utilities."""

import sys
from pathlib import Path

import pytest
import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from alignment import (
    apply_chat_template,
    dpo_loss,
    get_log_prob,
    pad_collate_fn,
    tokenize_row,
)
from sft.data import pad


# Use a tiny HF tokenizer for testing
TOKENIZER_ID = "Qwen/Qwen2.5-1.5B-Instruct"


@pytest.fixture(scope="module")
def tokenizer():
    tok = AutoTokenizer.from_pretrained(TOKENIZER_ID)
    tok.pad_token = tok.eos_token
    return tok


@pytest.fixture(scope="module")
def sample_row():
    return {
        "prompt": "What is the capital of France?",
        "chosen": "The capital of France is Paris.",
        "rejected": "I don't know.",
    }


# ---------------------------------------------------------------------------
# apply_chat_template
# ---------------------------------------------------------------------------


class TestApplyChatTemplate:
    def test_returns_expected_keys(self, tokenizer, sample_row):
        result = apply_chat_template(sample_row, tokenizer)
        assert set(result.keys()) == {"prompt", "chosen", "rejected"}

    def test_chosen_starts_without_prompt(self, tokenizer, sample_row):
        result = apply_chat_template(sample_row, tokenizer)
        # chosen should NOT contain the prompt text (it was sliced out)
        assert "capital of France?" not in result["chosen"]

    def test_rejected_starts_without_prompt(self, tokenizer, sample_row):
        result = apply_chat_template(sample_row, tokenizer)
        assert "capital of France?" not in result["rejected"]

    def test_prompt_contains_user_message(self, tokenizer, sample_row):
        result = apply_chat_template(sample_row, tokenizer)
        assert "capital of France" in result["prompt"]

    def test_chosen_contains_chosen_answer(self, tokenizer, sample_row):
        result = apply_chat_template(sample_row, tokenizer)
        assert "Paris" in result["chosen"]

    def test_rejected_contains_rejected_answer(self, tokenizer, sample_row):
        result = apply_chat_template(sample_row, tokenizer)
        assert "don't know" in result["rejected"]


# ---------------------------------------------------------------------------
# tokenize_row
# ---------------------------------------------------------------------------


class TestTokenizeRow:
    def test_returns_expected_keys(self, tokenizer, sample_row):
        formatted = apply_chat_template(sample_row, tokenizer)
        result = tokenize_row(formatted, tokenizer)
        assert set(result.keys()) == {
            "prompt_input_ids", "chosen_input_ids", "rejected_input_ids",
        }

    def test_prompt_truncation_left(self, tokenizer):
        """Prompt truncation keeps the LAST max_prompt_length tokens."""
        long_prompt = "hello " * 1000
        formatted = apply_chat_template(
            {"prompt": long_prompt, "chosen": "ok", "rejected": "no"},
            tokenizer,
        )
        result = tokenize_row(formatted, tokenizer, max_prompt_length=16)
        assert len(result["prompt_input_ids"]) <= 16
        # The last few tokens should be from the end of the prompt
        decoded = tokenizer.decode(result["prompt_input_ids"])
        assert "hello" in decoded

    def test_chosen_truncation_right(self, tokenizer, sample_row):
        """Chosen truncation keeps the FIRST max_completion_length tokens."""
        formatted = apply_chat_template(sample_row, tokenizer)
        result = tokenize_row(
            formatted, tokenizer,
            max_completion_length=2,
        )
        assert len(result["chosen_input_ids"]) <= 2

    def test_types_are_lists_of_ints(self, tokenizer, sample_row):
        formatted = apply_chat_template(sample_row, tokenizer)
        result = tokenize_row(formatted, tokenizer)
        for key in ["prompt_input_ids", "chosen_input_ids", "rejected_input_ids"]:
            assert isinstance(result[key], list)
            assert all(isinstance(x, int) for x in result[key])


# ---------------------------------------------------------------------------
# pad / pad_collate_fn
# ---------------------------------------------------------------------------


class TestPadCollateFn:
    def test_returns_expected_keys(self, tokenizer, sample_row):
        formatted = apply_chat_template(sample_row, tokenizer)
        tokenized = tokenize_row(formatted, tokenizer)
        # Wrap in a batch of 2 with the same sample repeated
        batch = [
            {k: torch.tensor(v) for k, v in tokenized.items()},
            {k: torch.tensor(v) for k, v in tokenized.items()},
        ]
        result = pad_collate_fn(batch, pad_token_id=tokenizer.pad_token_id)

        expected_keys = {
            "prompt_input_ids", "prompt_attn_mask",
            "chosen_input_ids", "chosen_attn_mask",
            "rejected_input_ids", "rejected_attn_mask",
        }
        assert set(result.keys()) == expected_keys

    def test_batch_dim(self, tokenizer, sample_row):
        formatted = apply_chat_template(sample_row, tokenizer)
        tokenized = tokenize_row(formatted, tokenizer)
        batch = [
            {k: torch.tensor(v) for k, v in tokenized.items()},
        ]
        result = pad_collate_fn(batch, pad_token_id=tokenizer.pad_token_id)
        for key in result:
            assert result[key].shape[0] == 1, f"{key} batch dim wrong"

    def test_prompt_left_padded(self, tokenizer):
        """Prompts of different lengths: left-side padding means the
        shorter prompt's tokens end at the same position."""
        short = apply_chat_template(
            {"prompt": "Hi?", "chosen": "A", "rejected": "B"},
            tokenizer,
        )
        long = apply_chat_template(
            {"prompt": "Hello, how are you today?", "chosen": "A", "rejected": "B"},
            tokenizer,
        )
        tok_short = tokenize_row(short, tokenizer)
        tok_long = tokenize_row(long, tokenizer)

        batch = [
            {k: torch.tensor(v) for k, v in tok_short.items()},
            {k: torch.tensor(v) for k, v in tok_long.items()},
        ]
        result = pad_collate_fn(batch, pad_token_id=tokenizer.pad_token_id)

        # In left-padding, the longer prompt's first token should be at
        # position 0, while the shorter prompt's first token should be
        # shifted right by the length difference.
        len_short = len(tok_short["prompt_input_ids"])
        len_long = len(tok_long["prompt_input_ids"])
        diff = len_long - len_short

        # The shorter prompt should have `diff` leading pad tokens (0)
        assert (result["prompt_input_ids"][0, :diff] == tokenizer.pad_token_id).all()
        # The actual tokens should start at position `diff`
        assert not (result["prompt_input_ids"][0, diff:] == tokenizer.pad_token_id).all()

    def test_attn_mask_shapes_match(self, tokenizer, sample_row):
        formatted = apply_chat_template(sample_row, tokenizer)
        tokenized = tokenize_row(formatted, tokenizer)
        batch = [
            {k: torch.tensor(v) for k, v in tokenized.items()},
        ]
        result = pad_collate_fn(batch, pad_token_id=tokenizer.pad_token_id)

        assert result["prompt_input_ids"].shape == result["prompt_attn_mask"].shape
        assert result["chosen_input_ids"].shape == result["chosen_attn_mask"].shape
        assert result["rejected_input_ids"].shape == result["rejected_attn_mask"].shape

    def test_variable_length_batch(self, tokenizer):
        rows = [
            apply_chat_template(
                {"prompt": "A?", "chosen": "X", "rejected": "Y"},
                tokenizer,
            ),
            apply_chat_template(
                {"prompt": "BB?", "chosen": "XX", "rejected": "YY"},
                tokenizer,
            ),
        ]
        tokenized = [tokenize_row(r, tokenizer) for r in rows]
        batch = [
            {k: torch.tensor(v) for k, v in t.items()}
            for t in tokenized
        ]
        result = pad_collate_fn(batch, pad_token_id=tokenizer.pad_token_id)

        # All sequences in the same field should share the same length
        assert result["prompt_input_ids"].shape[1] == result["prompt_attn_mask"].shape[1]


# ---------------------------------------------------------------------------
# get_log_prob
# ---------------------------------------------------------------------------


class TestGetLogProb:
    def test_output_shape(self):
        logits = torch.randn(4, 8, 100)
        labels = torch.randint(0, 100, (4, 8))
        mask = torch.ones(4, 8)
        lp = get_log_prob(logits, labels, mask)
        assert lp.shape == (4,)

    def test_masked_positions_ignored(self):
        """Positions with mask=0 should not contribute to the sum."""
        logits = torch.randn(1, 8, 100)
        labels = torch.randint(0, 100, (1, 8))
        mask = torch.ones(1, 8)
        mask[:, 4:] = 0

        lp_masked = get_log_prob(logits, labels, mask)
        lp_full = get_log_prob(logits, labels, torch.ones_like(mask))
        assert lp_masked > lp_full  # masked sum is less negative

    def test_gradient_flows(self):
        logits = torch.randn(2, 8, 100, requires_grad=True)
        labels = torch.randint(0, 100, (2, 8))
        mask = torch.ones(2, 8)
        lp = get_log_prob(logits, labels, mask)
        loss = lp.sum()
        loss.backward()
        assert logits.grad is not None

    def test_zeros_for_all_masked(self):
        """If all positions are masked, log-prob should be 0."""
        logits = torch.randn(1, 8, 100)
        labels = torch.randint(0, 100, (1, 8))
        mask = torch.zeros(1, 8)
        lp = get_log_prob(logits, labels, mask)
        assert torch.allclose(lp, torch.zeros(1), atol=1e-6)


# ---------------------------------------------------------------------------
# dpo_loss
# ---------------------------------------------------------------------------


class TestDPOLoss:
    def test_output_is_scalar(self):
        c = torch.randn(4)
        r = torch.randn(4)
        rc = torch.randn(4)
        rr = torch.randn(4)
        loss, acc, margin = dpo_loss(c, r, rc, rr, beta=1.0)
        assert loss.ndim == 0
        assert acc.ndim == 0
        assert margin.ndim == 0

    def test_loss_positive(self):
        """DPO loss should always be positive (log-sigmoid of any real
        number is negative, so -log-sigmoid is positive)."""
        c = torch.randn(4)
        r = torch.randn(4)
        rc = torch.randn(4)
        rr = torch.randn(4)
        loss, _, _ = dpo_loss(c, r, rc, rr, beta=1.0)
        assert loss.item() > 0

    def test_perfect_preference(self):
        """If the policy strongly prefers the chosen response, the loss
        should be near 0 and accuracy = 1."""
        c = torch.tensor([-5.0])   # low log-prob  (good)
        r = torch.tensor([-20.0])  # very low log-prob (bad)
        rc = torch.tensor([-10.0]) # reference similar
        rr = torch.tensor([-10.0])
        loss, acc, margin = dpo_loss(c, r, rc, rr, beta=1.0)
        assert acc.item() == 1.0
        assert loss.item() < 0.5

    def test_gradient_flows(self):
        c = torch.randn(4, requires_grad=True)
        r = torch.randn(4, requires_grad=True)
        rc = torch.randn(4)
        rr = torch.randn(4)
        loss, _, _ = dpo_loss(c, r, rc, rr, beta=1.0)
        loss.backward()
        assert c.grad is not None
        assert r.grad is not None

    def test_beta_scaling(self):
        """Higher beta should increase reward margins."""
        c = torch.tensor([-5.0, -5.0])
        r = torch.tensor([-20.0, -20.0])
        rc = torch.tensor([-10.0, -10.0])
        rr = torch.tensor([-10.0, -10.0])

        _, _, m1 = dpo_loss(c, r, rc, rr, beta=1.0)
        _, _, m2 = dpo_loss(c, r, rc, rr, beta=5.0)
        assert m2.abs().item() > m1.abs().item()
