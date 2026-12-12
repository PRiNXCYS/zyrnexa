from dataclasses import dataclass


@dataclass
class ZyrnexaConfig:

    # Vocabulary size from the BPE tokenizer
    vocab_size: int = 315

    # Maximum number of tokens the model can process at once
    context_length: int = 256

    # Size of each token representation
    embedding_dim: int = 128

    # Number of Transformer blocks
    num_layers: int = 4

    # Number of attention heads
    num_heads: int = 4

    # Hidden size of the feed-forward network
    feed_forward_dim: int = 512

    # Dropout probability
    dropout: float = 0.0