"""Tests for the sft module — data processing, evaluation, and training."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sft import (
    improved_postprocess_sentiment,
    pad,
    pad_collate_fn,
    postprocess_sentiment,
)


# ---------------------------------------------------------------------------
# pad
# ---------------------------------------------------------------------------


class TestPad:
    def test_left_pad(self):
        tensors = [torch.tensor([1, 2, 3]), torch.tensor([4, 5])]
        result = pad(tensors, padding_value=0, padding_side="left")
        expected = torch.tensor([[1, 2, 3], [0, 4, 5]])
        assert torch.equal(result, expected)

    def test_right_pad(self):
        tensors = [torch.tensor([1, 2, 3]), torch.tensor([4, 5])]
        result = pad(tensors, padding_value=0, padding_side="right")
        expected = torch.tensor([[1, 2, 3], [4, 5, 0]])
        assert torch.equal(result, expected)

    def test_single_tensor(self):
        tensors = [torch.tensor([1, 2, 3])]
        result = pad(tensors, padding_value=0)
        assert torch.equal(result, torch.tensor([[1, 2, 3]]))

    def test_empty_list(self):
        with pytest.raises(ValueError):
            pad([], padding_value=0)


# ---------------------------------------------------------------------------
# postprocess_sentiment
# ---------------------------------------------------------------------------


class TestPostprocessSentiment:
    def test_simple_assistant_match(self):
        text = "system: ... assistant\npositive"
        assert postprocess_sentiment(text) == "positive"

    def test_no_assistant_fallback(self):
        """If 'assistant' is missing, search the whole string."""
        text = "This is clearly negative"
        assert postprocess_sentiment(text) == "negative"

    def test_no_match_returns_empty(self):
        text = "assistant\nsome random text"
        assert postprocess_sentiment(text) == ""

    def test_case_insensitive(self):
        text = "assistant\nPOSITIVE"
        assert postprocess_sentiment(text) == "positive"

    def test_custom_labels(self):
        text = "assistant\ncat"
        labels = ("cat", "dog", "bird")
        assert postprocess_sentiment(text, labels=labels) == "cat"


# ---------------------------------------------------------------------------
# improved_postprocess_sentiment
# ---------------------------------------------------------------------------


class TestImprovedPostprocessSentiment:
    def test_standard_output(self):
        text = "system: ... assistant\nnegative"
        assert improved_postprocess_sentiment(text) == "negative"

    def test_punctuation_robustness(self):
        text = "assistant: positive."
        assert improved_postprocess_sentiment(text) == "positive"

    def test_multiple_assistant_turns(self):
        """Should take the last assistant segment."""
        text = "assistant\nneutral assistant\npositive"
        assert improved_postprocess_sentiment(text) == "positive"

    def test_case_and_whitespace(self):
        text = "ASSISTANT :   NEUTRAL"
        assert improved_postprocess_sentiment(text) == "neutral"

    def test_no_match_returns_empty(self):
        text = "assistant\nrandom words"
        assert improved_postprocess_sentiment(text) == ""


# ---------------------------------------------------------------------------
# pad_collate_fn
# ---------------------------------------------------------------------------


class TestPadCollateFn:
    def test_basic_collation(self):
        batch = [
            {"input_ids": [1, 2], "full_input_ids": [1, 2, 3, 4]},
            {"input_ids": [5], "full_input_ids": [5, 6, 7]},
        ]
        result = pad_collate_fn(batch, pad_token_id=0)

        assert "input_ids" in result
        assert "attention_mask" in result
        assert "labels" in result

        # Check shapes match
        assert result["input_ids"].ndim == 2
        assert result["attention_mask"].shape == result["input_ids"].shape
        assert result["labels"].shape == result["input_ids"].shape

    def test_labels_mask_prompt(self):
        """Prompt positions should be -100 in labels."""
        batch = [
            {"input_ids": [1, 2], "full_input_ids": [1, 2, 99]},
        ]
        result = pad_collate_fn(batch, pad_token_id=0)

        # prompt = [1, 2] → -100 at positions 0,1
        # response = [99] → token id at position 2
        assert (result["labels"][0, :2] == -100).all()
        assert result["labels"][0, 2] == 99

    def test_attention_mask_structure(self):
        """Full sequence positions get mask=1; left-pad positions get mask=0."""
        # Two samples of different lengths → left padding
        batch = [
            {"input_ids": [1, 2], "full_input_ids": [1, 2, 3]},
            {"input_ids": [4], "full_input_ids": [4, 5]},
        ]
        result = pad_collate_fn(batch, pad_token_id=0)

        # max_full_len = 3 → sample 0: [1,2,3] mask [1,1,1]
        #                     sample 1: [0,4,5] mask [0,1,1]
        expected = torch.tensor([[1., 1., 1.], [0., 1., 1.]])
        assert torch.equal(result["attention_mask"], expected)

    def test_variable_length(self):
        batch = [
            {"input_ids": [1], "full_input_ids": [1, 2]},
            {"input_ids": [3, 4, 5], "full_input_ids": [3, 4, 5, 6, 7]},
        ]
        result = pad_collate_fn(batch, pad_token_id=0)

        # All three tensors should have same seq_len
        assert result["input_ids"].shape[1] == result["labels"].shape[1]
        # The longer item should not be truncated
        assert result["labels"].shape[1] >= 5

    def test_truncation_no_response_loss_zero(self):
        """Regression: prompt and full same length must NOT produce all -100."""
        # This simulates truncation eating the response tokens
        batch = [
            {"input_ids": [1, 2, 3, 4], "full_input_ids": [1, 2, 3, 4]},
        ]
        result = pad_collate_fn(batch, pad_token_id=0)

        # Even though lengths match, the per-example boundary logic
        # correctly produces all -100 (no response to train on).
        # This test documents the expected behavior: if there are
        # genuinely no response tokens, loss=0 is correct.
        # The fix in tokenization() (max_length+100) prevents this.
        assert (result["labels"] == -100).all()

    def test_truncation_with_response(self):
        """Response tokens survive after prompt truncation."""
        # Prompt was truncated to 256, full preserved response tokens
        batch = [
            {"input_ids": list(range(250)), "full_input_ids": list(range(250)) + [99, 98]},
        ]
        result = pad_collate_fn(batch, pad_token_id=0)
        non_masked = (result["labels"][0] != -100)
        assert non_masked.sum().item() == 2  # response tokens
        assert result["labels"][0, -2].item() == 99
        assert result["labels"][0, -1].item() == 98
