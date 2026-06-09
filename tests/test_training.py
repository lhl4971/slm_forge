"""Tests for data and trainer modules."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import TextDataset, create_dataloader, data_collator
from tokenizer import ByteLevelBPETokenizer
from tokenizer.utils import bytes_to_unicode
from trainer import (
    Trainer,
    cross_entropy_loss,
    get_linear_schedule_with_warmup,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def tiny_tokenizer():
    b2u = bytes_to_unicode()
    vocab = {v: k for k, v in b2u.items()}
    vocab["[EOS]"] = len(vocab)
    return ByteLevelBPETokenizer(vocab, merges=[], eos_token="[EOS]")


# ---------------------------------------------------------------------------
# TextDataset
# ---------------------------------------------------------------------------


class TestTextDataset:
    def test_len(self, tiny_tokenizer):
        ds = TextDataset(["a", "b", "c"], tiny_tokenizer)
        assert len(ds) == 3

    def test_getitem_returns_list(self, tiny_tokenizer):
        ds = TextDataset(["hello world"], tiny_tokenizer)
        item = ds[0]
        assert isinstance(item, list)
        assert all(isinstance(i, int) for i in item)


# ---------------------------------------------------------------------------
# data_collator & create_dataloader
# ---------------------------------------------------------------------------


class TestDataCollator:
    def test_shapes(self, tiny_tokenizer):
        seqs = [tiny_tokenizer.encode("hello"), tiny_tokenizer.encode("world")]
        input_ids, mask = data_collator(seqs, pad_token_id=0, max_seq_len=16)
        # Both sequences have the same length (bytes + EOS)
        seq_len_expected = len(tiny_tokenizer.encode("hello"))
        assert input_ids.shape == (2, seq_len_expected)
        assert mask.shape == (2, seq_len_expected)

    def test_padding(self, tiny_tokenizer):
        seqs = [
            tiny_tokenizer.encode("hi"),
            tiny_tokenizer.encode("longer sentence here"),
        ]
        input_ids, mask = data_collator(seqs, pad_token_id=0, max_seq_len=32)
        assert input_ids.shape[1] > 2
        # The shorter sequence should have pad tokens at the end
        assert (mask[0, input_ids.shape[1] - 1 :] == 0).all()

    def test_truncation(self, tiny_tokenizer):
        long_seq = tiny_tokenizer.encode("a " * 50)
        input_ids, mask = data_collator([long_seq], pad_token_id=0, max_seq_len=16)
        assert input_ids.shape[1] <= 16


class TestCreateDataloader:
    def test_batch_output(self, tiny_tokenizer):
        ds = TextDataset(["hello", "world", "foo", "bar"], tiny_tokenizer)
        loader = create_dataloader(
            ds,
            pad_token_id=tiny_tokenizer.eos_token_id,
            max_seq_len=16,
            batch_size=2,
            is_train=False,
        )
        for batch in loader:
            input_ids, mask = batch
            assert input_ids.shape[0] == 2
            assert mask.shape == input_ids.shape
            break

    def test_train_shuffles(self, tiny_tokenizer):
        ds = TextDataset(["a", "b", "c", "d"], tiny_tokenizer)
        loader = create_dataloader(
            ds,
            pad_token_id=tiny_tokenizer.eos_token_id,
            max_seq_len=16,
            batch_size=2,
            is_train=True,
        )
        batches = [batch for batch in loader]
        assert len(batches) == 2  # drop_last=True so 4 // 2 = 2


# ---------------------------------------------------------------------------
# cross_entropy_loss
# ---------------------------------------------------------------------------


class TestCrossEntropyLoss:
    def test_scalar_output(self):
        logits = torch.randn(2, 8, 100)
        input_ids = torch.randint(0, 100, (2, 8))
        mask = torch.ones(2, 8)
        loss = cross_entropy_loss(input_ids, mask, logits)
        assert loss.ndim == 0  # scalar

    def test_mask_does_not_crash(self):
        """Loss with a mask returns a valid scalar."""
        logits = torch.randn(2, 8, 100)
        input_ids = torch.randint(0, 100, (2, 8))
        mask = torch.ones(2, 8)
        mask[:, 4:] = 0

        loss = cross_entropy_loss(input_ids, mask, logits)
        assert loss.ndim == 0

    def test_gradient_flows(self):
        logits = torch.randn(1, 8, 100, requires_grad=True)
        input_ids = torch.randint(0, 100, (1, 8))
        mask = torch.ones(1, 8)
        loss = cross_entropy_loss(input_ids, mask, logits)
        loss.backward()
        assert logits.grad is not None


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------


class TestScheduler:
    def test_warmup_then_decay(self):
        opt = torch.optim.SGD([torch.nn.Parameter(torch.randn(10))], lr=1.0)
        sched = get_linear_schedule_with_warmup(opt, 5, 20)
        lrs = []
        for _ in range(20):
            lrs.append(sched.get_last_lr()[0])
            opt.step()
            sched.step()
        assert lrs[0] < lrs[4]   # warmup phase
        assert lrs[5] > lrs[6]   # peak at step 5, then decay
        assert lrs[-1] < lrs[5]  # final LR is below peak

    def test_assert_raises(self):
        opt = torch.optim.SGD([torch.nn.Parameter(torch.randn(10))], lr=1.0)
        with pytest.raises(AssertionError):
            get_linear_schedule_with_warmup(opt, 10, 5)


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


class TestTrainer:
    def test_device_detection(self):
        trainer = Trainer(n_steps=1)
        assert trainer.device in ("cuda", "mps", "cpu")

    def test_validate_returns_float(self, tiny_tokenizer):
        from models import model_configs, TransformerForCausalLM

        cfg = model_configs["nano"]
        cfg.max_seq_len = 32
        model = TransformerForCausalLM(cfg)
        ds = TextDataset(["hello world", "test data"], tiny_tokenizer)
        loader = create_dataloader(
            ds,
            pad_token_id=tiny_tokenizer.eos_token_id,
            max_seq_len=32,
            batch_size=2,
            is_train=False,
        )
        trainer = Trainer(n_steps=1)
        model = model.to(trainer.device)
        # ensure .item() works on the returned value
        val_loss = trainer.validate(model, loader)
        assert isinstance(val_loss.item(), float)

    def test_run_completes(self, tiny_tokenizer):
        from models import model_configs, TransformerForCausalLM

        cfg = model_configs["nano"]
        cfg.max_seq_len = 32
        model = TransformerForCausalLM(cfg)
        ds = TextDataset(
            ["hello"] * 8 + ["world"] * 8, tiny_tokenizer
        )
        train_loader = create_dataloader(
            ds,
            pad_token_id=tiny_tokenizer.eos_token_id,
            max_seq_len=32,
            batch_size=4,
            is_train=True,
        )
        val_loader = create_dataloader(
            ds,
            pad_token_id=tiny_tokenizer.eos_token_id,
            max_seq_len=32,
            batch_size=4,
            is_train=False,
        )
        trainer = Trainer(
            learning_rate=3e-4,
            n_steps=3,
            val_every_n_steps=2,
            plot_every_n_steps=1,
        )
        trainer.run(model, train_loader, val_loader)
        # If we got here without error, the run succeeded
        assert True
