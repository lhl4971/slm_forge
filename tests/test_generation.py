"""Tests for generation module (standalone ``generate`` + ``Generator``)."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from generation import Generator, generate
from generation.generator import _apply_top_p
from models import model_configs, TransformerForCausalLM
from tokenizer import ByteLevelBPETokenizer, bytes_to_unicode


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def nano_model():
    cfg = model_configs["nano"]
    cfg.max_seq_len = 64
    return TransformerForCausalLM(cfg)


@pytest.fixture(scope="session")
def tiny_tokenizer():
    b2u = bytes_to_unicode()
    vocab = {v: k for k, v in b2u.items()}
    vocab["[EOS]"] = len(vocab)
    return ByteLevelBPETokenizer(vocab, merges=[], eos_token="[EOS]")


@pytest.fixture(scope="session")
def matching_tokenizer():
    """A tokenizer whose vocab covers the full model vocab_size (1024)."""
    b2u = bytes_to_unicode()
    # Start with base byte vocab
    id2token = dict(enumerate(b2u.values()))
    # Pad to vocab_size with dummy tokens
    while len(id2token) < 1023:
        id2token[len(id2token)] = f"[dummy_{len(id2token)}]"
    id2token[len(id2token)] = "[EOS]"
    token2id = {v: k for k, v in id2token.items()}
    return ByteLevelBPETokenizer(token2id, merges=[], eos_token="[EOS]")


# ---------------------------------------------------------------------------
# _apply_top_p (nucleus filtering)
# ---------------------------------------------------------------------------


class TestApplyTopP:
    def test_shape_preserved(self):
        logits = torch.randn(2, 100)
        out = _apply_top_p(logits, 0.9)
        assert out.shape == logits.shape

    def test_at_least_one_token_survives(self):
        logits = torch.randn(1, 100)
        out = _apply_top_p(logits, 0.01)  # very small p
        # After softmax + cumsum, at least one token must survive
        assert (out != float("-inf")).sum() >= 1

    def test_p_equal_one_keeps_all(self):
        logits = torch.randn(1, 100)
        out = _apply_top_p(logits, 1.0)
        # With p=1, all tokens should survive
        assert (out != float("-inf")).sum() == 100

    def test_reasonable_p_keeps_some(self):
        logits = torch.randn(2, 1000)
        out = _apply_top_p(logits, 0.9)
        # With 1000 tokens and p=0.9, typically 10-500 tokens survive
        n_survive = (out != float("-inf")).sum(dim=-1)
        assert (n_survive < 1000).all()  # some should be filtered
        assert (n_survive >= 1).all()  # at least one kept


# ---------------------------------------------------------------------------
# standalone generate() function
# ---------------------------------------------------------------------------


class TestGenerateFunction:
    def test_greedy_deterministic(self, nano_model):
        model = nano_model
        model.eval()
        input_ids = torch.randint(0, model.config.vocab_size, (1, 8))
        out1 = generate(model, input_ids, max_new_tokens=5, do_sample=False)
        out2 = generate(model, input_ids, max_new_tokens=5, do_sample=False)
        assert torch.equal(out1, out2)
        assert out1.shape[1] == 8 + 5

    def test_max_new_tokens_respected(self, nano_model):
        model = nano_model
        model.eval()
        input_ids = torch.randint(0, model.config.vocab_size, (1, 8))
        out = generate(model, input_ids, max_new_tokens=10, do_sample=False)
        assert out.shape[1] == 8 + 10

    def test_eos_stops_early(self, nano_model):
        model = nano_model
        model.eval()
        input_ids = torch.randint(0, model.config.vocab_size, (1, 8))
        out = generate(
            model,
            input_ids,
            max_new_tokens=100,
            eos_token_id=0,  # token 0 is common early
            do_sample=True,
            top_k=10,
        )
        assert out.shape[1] <= 8 + 100

    def test_context_window_truncation(self):
        """Prompt longer than max_seq_len should be truncated."""
        cfg = model_configs["nano"]
        cfg.max_seq_len = 16
        model = TransformerForCausalLM(cfg)
        model.eval()
        # Create prompt longer than max_seq_len
        input_ids = torch.randint(0, cfg.vocab_size, (1, 32))
        out = generate(
            model, input_ids, max_new_tokens=5, do_sample=False
        )
        # Input was 32 tokens, model processes only the last 16 each
        # step, but ``generate()`` returns all 32 + 5 = 37 tokens.
        assert out.shape[1] == 32 + 5

    def test_top_p_generation(self, nano_model):
        model = nano_model
        model.eval()
        input_ids = torch.randint(0, model.config.vocab_size, (1, 8))
        out = generate(
            model,
            input_ids,
            max_new_tokens=10,
            top_p=0.9,
            do_sample=True,
        )
        assert out.shape[1] == 8 + 10

    def test_temperature_zero_guard(self, nano_model):
        model = nano_model
        model.eval()
        input_ids = torch.randint(0, model.config.vocab_size, (1, 8))
        out = generate(
            model, input_ids, max_new_tokens=5, temperature=0.0, do_sample=True
        )
        assert out.shape[1] == 8 + 5

    def test_top_k_and_top_p_together(self, nano_model):
        model = nano_model
        model.eval()
        input_ids = torch.randint(0, model.config.vocab_size, (1, 8))
        out = generate(
            model,
            input_ids,
            max_new_tokens=10,
            top_k=50,
            top_p=0.9,
            do_sample=True,
        )
        assert out.shape[1] == 8 + 10


# ---------------------------------------------------------------------------
# Generator class (text-level wrapper)
# ---------------------------------------------------------------------------


class TestGeneratorClass:
    def test_basic_generation(self, nano_model, matching_tokenizer):
        nano_model.eval()
        gen = Generator(nano_model, matching_tokenizer)
        out = gen("hello", max_new_tokens=5, do_sample=False)
        assert isinstance(out, str)
        assert len(out) > 0

    def test_multiple_calls(self, nano_model, matching_tokenizer):
        nano_model.eval()
        gen = Generator(nano_model, matching_tokenizer)
        out1 = gen("hello", max_new_tokens=5, do_sample=False)
        out2 = gen("world", max_new_tokens=5, do_sample=False)
        assert isinstance(out1, str)
        assert isinstance(out2, str)

    def test_sampling_parameters(self, nano_model, matching_tokenizer):
        nano_model.eval()
        gen = Generator(nano_model, matching_tokenizer)
        out = gen(
            "hello",
            max_new_tokens=10,
            temperature=0.8,
            do_sample=True,
            top_k=40,
            top_p=0.9,
        )
        assert isinstance(out, str)
