# SmallLM-Forge

**A Modular Toolkit for Small Language Model Pretraining, PEFT, and Preference Alignment**

SmallLM-Forge is a small-scale, reproducible Python toolkit that covers the core stages of language model development — from tokenizer training and decoder-only pretraining, through parameter-efficient fine-tuning (PEFT), to preference alignment via Direct Preference Optimization (DPO). The project is designed for research, learning, and interpretable experimentation rather than production deployment.

[//]: # (Add CI badges here if applicable)

---

## Motivation

Modern large language models are built from three conceptual stages: **pretraining** on large corpora to learn general language representations, **supervised fine-tuning (SFT)** to adapt the model to specific tasks, and **preference alignment** to steer outputs toward human-desired qualities such as helpfulness or harmlessness. Each stage involves distinct techniques — tokenizer construction, causal language modelling, parameter-efficient adapters, and reinforcement-learning-based optimisation — that are rarely implemented in a single, unified codebase.

SmallLM-Forge provides a self-contained implementation of this full pipeline at a scale that remains accessible on consumer hardware. Every component is written from scratch in PyTorch, with interpretability and reproducibility as first-class concerns. The project is suitable for:

- Understanding the internals of BPE tokenization, RoPE-attention Transformers, LoRA/DoRA adapters, and DPO alignment.
- Reproducing small-scale experiments across the full LLM development pipeline.
- Serving as a starting point for research extensions in efficient training and alignment.

---

## Main Features

### A. Tokenizer & Pretraining

- **Byte-level BPE tokenizer** — GPT-2-style byte-level BPE trained from scratch (`tokenizer.trainer.train`), with a `ByteLevelBPETokenizer` class for encoding, decoding, and Hugging Face Hub push/pull.
- **Decoder-only Transformer** — A MiniLlama-style architecture with Rotary Positional Embeddings (RoPE), Grouped-Query Attention (GQA), SwiGLU activation, and RMSNorm pre-normalisation.
- **Configurable model sizes** — Three preset configurations (`nano`, `mini`, `small`) defined in `models.config`, with parametrisable depth, width, head count, and vocabulary size.
- **Causal language modelling** — Masked cross-entropy loss that accounts for padding positions.
- **Training loop** — `Trainer` class with AdamW, linear warmup + linear decay scheduling, gradient clipping, periodic validation, and live loss plots via `liveloosplot`.
- **Autoregressive generation** — Greedy decoding and sampling with optional top-k and top-p (nucleus) filtering, implemented both as a standalone `generate()` function and a text-level `Generator` class.
- **Hugging Face Hub integration** — Model save/load via `PyTorchModelHubMixin`; tokenizer and adapter push/pull support.

### B. PEFT / LoRA-based SFT

- **LoRA (Low-Rank Adaptation)** — `LinearWithLoRA` wrapper that injects a trainable low-rank update into any `nn.Linear` layer.
- **DoRA (Weight-Decomposed Low-Rank Adaptation)** — An extension that applies magnitude-normalised weight updates (optional, toggled via `use_dora=True`).
- **Adapter injection** — `apply_peft_to_module` recursively replaces target submodules (e.g. `q_proj`, `v_proj`) by leaf name, supported by `freeze_layers` to freeze all base-model parameters.
- **Adapter persistence** — `save_adapter` / `load_adapter` serialise only the small adapter matrices (not the base model) to disk; `push_adapter_to_hub` uploads adapters independently.
- **Supervised fine-tuning workflow** — `sft.train_model` provides a training loop for Hugging Face-style models, with per-epoch macro F1 evaluation on sentiment-classification datasets (tweet_eval-style).
- **SFT data utilities** — Chat-template formatting, tokenisation with prompt/response boundary detection, and a `pad_collate_fn` that constructs `labels` tensors with prompt positions masked (`-100`).

### C. Preference Alignment

- **DPO (Direct Preference Optimization)** — A self-contained implementation of the DPO loss (`alignment.dpo_loss`) and training loop (`alignment.dpo_train`) that jointly computes policy and reference model log-probabilities.
- **Preference dataset utilities** — `apply_chat_template` converts raw preference triples (prompt, chosen, rejected) into chat-formatted strings; `tokenize_row` handles left-side prompt truncation and right-side completion truncation; `pad_collate_fn` produces padded batches with attention masks for all three sequences.
- **Training helpers** — `set_seed` for reproducibility; `disable_dropout_in_model` for alignment-phase dropout deactivation.
- **Reward metrics** — Reward accuracy and reward margins computed from the DPO implicit reward formulation.

---

## Repository Structure

```
slm_forge/
├── tokenizer/                 # Byte-level BPE tokenizer
│   ├── bpe_tokenizer.py       #   Encode, decode, HF Hub push/pull
│   ├── trainer.py             #   BPE merge training
│   └── utils.py               #   bytes_to_unicode, whitespace splitter
├── models/                    # Decoder-only Transformer
│   ├── config.py              #   TransformerConfig, model_configs
│   ├── llama.py               #   TransformerForCausalLM
│   ├── block.py               #   Transformer block (pre-norm + residual)
│   ├── attention.py           #   GQA + RoPE causal self-attention
│   ├── positional.py          #   RoPE computation
│   ├── rmsnorm.py             #   RMSNorm
│   └── swiglu.py              #   SwiGLU feed-forward
├── data/                      # Data utilities
│   ├── dataset.py             #   TextDataset
│   └── collator.py            #   Padding collation, create_dataloader
├── trainer/                   # Training infrastructure
│   ├── trainer.py             #   Trainer (training + validation loop)
│   ├── loss.py                #   Masked cross-entropy loss
│   └── scheduler.py           #   Linear warmup + decay scheduler
├── generation/                # Text generation
│   └── generator.py           #   generate() function, Generator class
├── peft/                      # PEFT / LoRA / DoRA
│   ├── lora.py                #   LoRALayer, LinearWithLoRA
│   ├── io.py                  #   Adapter save, load, push to Hub
│   └── utils.py               #   apply_peft_to_module, freeze_layers
├── sft/                       # Supervised fine-tuning
│   ├── data.py                #   Chat formatting, tokenisation, collation
│   ├── train.py               #   SFT training loop
│   └── eval.py                #   Macro F1 evaluation, post-processing
├── alignment/                 # Preference alignment (DPO)
│   ├── dpo_loss.py            #   DPO loss, log-prob extraction
│   ├── dpo_train.py           #   DPO training loop
│   ├── data.py                #   Preference data formatting, collation
│   └── utils.py               #   set_seed, disable_dropout
├── tests/                     # pytest test suite
│   ├── test_model.py
│   ├── test_tokenizer.py
│   ├── test_training.py
│   ├── test_peft.py
│   ├── test_peft_io.py
│   ├── test_sft.py
│   ├── test_alignment.py
│   └── test_generation.py
└── playground/                # Jupyter notebooks
    ├── wiki103_pretrain.ipynb
    ├── peft_sft_playground.ipynb
    └── rlhf_playground.ipynb
```

---

## Installation

The repository is structured as a collection of importable Python modules. To use it, clone the repository and install the dependencies:

```bash
git clone https://github.com/lhl4971/slm_forge.git
cd slm_forge
pip install torch tqdm numpy regex livelossplot scikit-learn
pip install transformers datasets huggingface_hub  # optional, for SFT / alignment / Hub features
```

Dependencies by module:

| Module | Core dependencies | Optional |
|--------|------------------|----------|
| `tokenizer` | `torch`, `regex`, `tqdm` | `huggingface_hub` |
| `models` | `torch` | `huggingface_hub` |
| `data` | `torch` | — |
| `trainer` | `torch`, `tqdm`, `livelossplot` | — |
| `generation` | `torch` | — |
| `peft` | `torch`, `numpy` | `huggingface_hub` |
| `sft` | `torch`, `tqdm`, `scikit-learn` | `transformers`, `datasets` |
| `alignment` | `torch`, `tqdm`, `numpy` | `transformers` |

Tests additionally require `pytest`.

---

## Quick Start

### Training a tokenizer

```python
from tokenizer import train, ByteLevelBPETokenizer

data = ["Hello world", "Hello there", "General Kenobi"]
vocab, merges = train(data, vocab_size=260, special_tokens=["[EOS]"])
tokenizer = ByteLevelBPETokenizer(vocab, merges, eos_token="[EOS]")

ids = tokenizer.encode("Hello world")
# → [33, 72, 76, 76, 79, 87, 15, 87, 79, 82, 76, 68, 259]  (example)
decoded = tokenizer.decode(ids)
# → "Hello world"
```

### Creating and running a model

```python
from models import TransformerForCausalLM, model_configs

cfg = model_configs["nano"]               # 3 layers, 4 heads, 96-dim
cfg.vocab_size = 260
cfg.max_seq_len = 128
model = TransformerForCausalLM(cfg)        # prints parameter count

# Forward pass
import torch
x = torch.randint(0, cfg.vocab_size, (2, 16))
logits = model(x)                          # [2, 16, 260]

# Generation
input_ids = torch.randint(0, cfg.vocab_size, (1, 8))
out = model.generate(input_ids, max_new_tokens=20, eos_token_id=0, do_sample=True, top_k=10)
```

### Running a full training loop

```python
from tokenizer import ByteLevelBPETokenizer, bytes_to_unicode
from data import TextDataset, create_dataloader
from models import model_configs, TransformerForCausalLM
from trainer import Trainer

# Build a minimal tokenizer
b2u = bytes_to_unicode()
vocab = {v: k for k, v in b2u.items()}
vocab["[EOS]"] = len(vocab)
tokenizer = ByteLevelBPETokenizer(vocab, merges=[], eos_token="[EOS]")

# Model
cfg = model_configs["nano"]
cfg.vocab_size = len(vocab)
cfg.max_seq_len = 64
model = TransformerForCausalLM(cfg)

# Data
texts = ["Your training corpus goes here"] * 64
dataset = TextDataset(texts, tokenizer)
train_loader = create_dataloader(dataset, pad_token_id=tokenizer.eos_token_id,
                                 max_seq_len=64, batch_size=4, is_train=True)
val_loader = create_dataloader(dataset, pad_token_id=tokenizer.eos_token_id,
                               max_seq_len=64, batch_size=4, is_train=False)

trainer = Trainer(learning_rate=3e-4, n_steps=1000, val_every_n_steps=200)
trainer.run(model, train_loader, val_loader)
```

### Applying LoRA fine-tuning

```python
from models import TransformerForCausalLM, model_configs
from peft import LinearWithLoRA, apply_peft_to_module, freeze_layers

cfg = model_configs["nano"]
model = TransformerForCausalLM(cfg)

# Inject LoRA into query and output projections
apply_peft_to_module(model, LinearWithLoRA, r=4, alpha=8,
                     target_submodules=["q_proj", "out_proj"])
freeze_layers(model, patterns=["lora"])  # freeze everything except LoRA
```

### Running DPO alignment

```python
from alignment import train_dpo, set_seed

set_seed(42)
# model, ref_model: TransformerForCausalLM instances
# train_dataloader: DataLoader yielding preference batches
# optimizer: torch.optim.Optimizer

stats = train_dpo(model, ref_model, train_dataloader, optimizer, beta=0.1)
print(stats["loss"], stats["reward_accuracies"], stats["reward_margins"])
```

---

## Example Workflows

The three stages are designed to compose conceptually into a complete LLM development pipeline:

### Stage 1: Pretraining

Train a byte-level BPE tokenizer on a text corpus (e.g. WikiText-103), then pretrain a decoder-only Transformer using causal language modelling. The pretrained model and tokenizer can be pushed to the Hugging Face Hub for downstream use.

**Relevant modules:** `tokenizer`, `models`, `data`, `trainer`, `generation`

### Stage 2: PEFT / Supervised Fine-Tuning

Load a pretrained model, inject LoRA (or DoRA) adapters into the attention projections, freeze the base weights, and fine-tune on a supervised dataset (e.g. tweet sentiment classification). Adapters can be saved as small checkpoint files or pushed to the Hub independently of the base model.

**Relevant modules:** `peft`, `sft`

### Stage 3: Preference Alignment

Starting from a supervised fine-tuned model, collect or load preference data (prompt, chosen response, rejected response). Use DPO to optimise the policy model against a frozen reference model, directly aligning the model's outputs with human preferences without a separate reward model.

**Relevant modules:** `alignment`

> **Note:** The three stages are designed as a conceptual pipeline. Working end-to-end requires appropriate datasets — the repository provides the implementation infrastructure rather than pre-packaged data pipelines for each transition.

---

## Tests

The test suite covers core functionality across all modules. Run with:

```bash
python -m pytest tests/ -v
```

What the tests verify:

| Test file | Coverage |
|-----------|----------|
| `test_tokenizer.py` | `bytes_to_unicode` mapping, whitespace splitting, BPE training, encode/decode roundtrip, EOS handling, merge ordering |
| `test_model.py` | RMSNorm, causal self-attention (GQA, causality, masking), SwiGLU, transformer block, `TransformerForCausalLM` forward, gradient flow, generation (greedy, sampling, EOS stopping, temperature guard), RoPE |
| `test_training.py` | `TextDataset`, `data_collator` (padding, truncation), `create_dataloader`, cross-entropy loss, LR scheduler, `Trainer` device detection, validation, and training loop completion |
| `test_peft.py` | `LoRALayer` (shape, zero-init, gradient, alpha scaling), `LinearWithLoRA` (LoRA mode and DoRA mode), `apply_peft_to_module` (target matching, full model injection), `freeze_layers` |
| `test_peft_io.py` | Adapter parameter collection, metadata extraction, save/load roundtrip, strict/non-strict loading, missing file handling, dtype preservation |
| `test_sft.py` | Padding utilities (left/right), sentiment post-processing (standard and improved), collation function (labels masking, attention mask structure, truncation edge cases) |
| `test_alignment.py` | Chat template formatting, tokenisation, preference batch collation, log-probability extraction, DPO loss (positivity, perfect-preference convergence, gradient flow, beta scaling) |
| `test_generation.py` | Nucleus (top-p) filtering, standalone `generate()` (greedy determinism, max tokens, EOS, context truncation, top-p, temperature guard, top-k+top-p), `Generator` class |

---

## Released Artifacts

The following artifacts have been pushed to the Hugging Face Hub from the accompanying playground notebooks:

- [**liuhailin0123/wiki103-bpe-tokenizer**](https://huggingface.co/liuhailin0123/wiki103-bpe-tokenizer) — A byte-level BPE tokenizer trained on WikiText-103.
- [**liuhailin0123/wiki103-llama-mini**](https://huggingface.co/liuhailin0123/wiki103-llama-mini) — A pretrained "mini"-scale decoder-only Transformer (WikiText-103).

---

## Limitations

- **Small-scale models and datasets.** The model configurations (`nano` ~0.6M, `mini` ~6.7M, `small` ~19M parameters) are orders of magnitude smaller than modern LLMs. Training uses small toy or educational datasets (e.g. WikiText-103 subset, tweet_eval).
- **Not a production LLM training framework.** The implementation prioritises readability and educational clarity over throughput and distributed training. There is no sharding, no mixed-precision optimisers beyond basic FP16 support, and no multi-GPU or TPU parallelism.
- **No distributed training.** All training runs on a single device (CPU, GPU, or MPS).
- **No claims of competitive model performance.** The models are too small to achieve meaningful generalisation on complex language tasks. Results should be evaluated qualitatively and in relative terms (before/after fine-tuning or alignment), not against state-of-the-art benchmarks.
- **Intended for research, learning, and reproducible experimentation.** The codebase is best suited for understanding the mechanics of LLM training, prototyping new ideas, and running controlled small-scale experiments.

---

## License

MIT
