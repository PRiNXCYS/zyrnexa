from dataclasses import dataclass


@dataclass
class ZyrnexaConfigV3:
    vocab_size: int = 4000
    context_length: int = 256
    embedding_dim: int = 128
    num_layers: int = 4
    num_heads: int = 4
    feed_forward_dim: int = 512
    dropout: float = 0.0

    def __post_init__(self):
        if self.vocab_size < 260:
            raise ValueError("V3 vocabulary must be at least 260.")

        if self.embedding_dim % self.num_heads != 0:
            raise ValueError(
                "Embedding dimension must be divisible by number of heads."
            )

        if self.context_length < 2:
            raise ValueError("Context length must be at least 2.")