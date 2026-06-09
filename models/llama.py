"""Decoder-only Transformer for causal language modelling."""

import torch
import torch.nn as nn
from huggingface_hub import PyTorchModelHubMixin
from torch import Tensor
from torch.nn import functional as F

from .block import Block
from .config import TransformerConfig
from .rmsnorm import RMSNorm


class TransformerForCausalLM(nn.Module, PyTorchModelHubMixin):
    """Decoder-only Transformer for language modelling.

    Composes a token embedding, a stack of ``Block`` layers, a final
    RMSNorm, and a language-modelling head (tied weights optional).
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config

        # Expose frequently-used fields as attributes for convenience
        self.vocab_size = config.vocab_size
        self.max_seq_len = config.max_seq_len
        self.n_layer = config.n_layer
        self.n_head = config.n_head
        self.hidden_dim = config.hidden_dim
        self.dropout = config.dropout

        self.token_emb = nn.Embedding(self.vocab_size, self.hidden_dim)
        self.emb_dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_final = RMSNorm(config.hidden_dim)
        self.lm_head = nn.Linear(self.hidden_dim, self.vocab_size, bias=False)

        self.apply(self._init_weights)

        n_params = sum(p.numel() for p in self.parameters())
        print(f"Number of parameters: {n_params / 1e6:.2f}M")

    # ----- initialisation ---------------------------------------------------

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, RMSNorm):
            torch.nn.init.ones_(module.scale)

    # ----- forward ----------------------------------------------------------

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> Tensor:
        """Compute logits for the given input ids.

        Args:
            input_ids: Token ids ``[batch, seq_len]``.
            attention_mask: Padding mask ``[batch, seq_len]`` (1 = real).

        Returns:
            Logits ``[batch, seq_len, vocab_size]``.
        """
        x = self.token_emb(input_ids)
        x = self.emb_dropout(x)
        for layer in self.layers:
            x = layer(x, attention_mask)
        x = self.ln_final(x)
        return self.lm_head(x)

    # ----- generation -------------------------------------------------------

    @torch.inference_mode()
    def generate(
        self,
        idx: Tensor,
        max_new_tokens: int,
        eos_token_id: int,
        temperature: float = 1.0,
        do_sample: bool = False,
        top_k: int | None = None,
    ) -> Tensor:
        """Autoregressive completion of a conditioning sequence.

        Args:
            idx: Conditioning token ids ``[1, seq_len]``.
            max_new_tokens: Maximum number of tokens to generate.
            eos_token_id: Token id that stops generation.
            temperature: Softmax temperature (≥ 1e-9).
            do_sample: Sample vs greedy decoding.
            top_k: If set, only the *k* most probable logits survive.

        Returns:
            Completed sequence ``[1, out_len]``.
        """
        temperature = max(temperature, 1e-9)

        for _ in range(max_new_tokens):
            # Truncate to context window
            idx_cond = (
                idx
                if idx.shape[1] <= self.max_seq_len
                else idx[:, -self.max_seq_len:]
            )

            logits = self(idx_cond)
            logits = logits[:, -1, :] / temperature

            # Top-k filtering
            if top_k is not None:
                top_k_vals, _ = torch.topk(logits, top_k, dim=-1)
                logits[logits < top_k_vals[:, -1:]] = float("-inf")

            probs = F.softmax(logits, dim=-1)

            if do_sample:
                idx_next = torch.multinomial(probs, num_samples=1)
            else:
                idx_next = torch.argmax(probs, dim=-1, keepdim=True)

            idx = torch.cat((idx, idx_next), dim=1)

            if idx_next.item() == eos_token_id:
                break

        return idx
