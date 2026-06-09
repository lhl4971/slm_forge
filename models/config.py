"""Transformer model configuration."""

from dataclasses import dataclass


@dataclass
class TransformerConfig:
    """Hyper-parameters for a decoder-only Transformer.

    Attributes:
        n_layer: Number of transformer blocks.
        n_head: Number of query attention heads.
        n_kv_head: Number of key/value heads (GQA).
        hidden_dim: Hidden dimension of the model.
        intermediate_dim: Hidden dimension of the SwiGLU feed-forward.
        dropout: Dropout rate applied throughout the model.
        vocab_size: Size of the vocabulary.
        max_seq_len: Maximum sequence length (context window).
    """

    n_layer: int
    n_head: int
    n_kv_head: int
    hidden_dim: int
    intermediate_dim: int
    dropout: float = 0.1
    vocab_size: int = 1024
    max_seq_len: int = 128


# Pre-defined model sizes (params increase left to right)
model_configs: dict[str, TransformerConfig] = {
    "nano": TransformerConfig(
        n_layer=3, n_head=4, n_kv_head=2,
        hidden_dim=96, intermediate_dim=256,
    ),
    "mini": TransformerConfig(
        n_layer=6, n_head=6, n_kv_head=3,
        hidden_dim=384, intermediate_dim=1024,
    ),
    "small": TransformerConfig(
        n_layer=12, n_head=12, n_kv_head=6,
        hidden_dim=768, intermediate_dim=2048,
    ),
}
