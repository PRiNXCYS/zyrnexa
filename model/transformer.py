import torch.nn as nn

from attention import CausalSelfAttention
from feed_forward import FeedForward


class TransformerBlock(nn.Module):
    def __init__(
        self,
        embedding_dim,
        num_heads,
        context_length,
        feed_forward_dim,
        dropout=0.0
    ):
        super().__init__()

        self.attention_norm = nn.LayerNorm(
            embedding_dim
        )

        self.attention = CausalSelfAttention(
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            context_length=context_length,
            dropout=dropout
        )

        self.feed_forward_norm = nn.LayerNorm(
            embedding_dim
        )

        self.feed_forward = FeedForward(
            embedding_dim=embedding_dim,
            feed_forward_dim=feed_forward_dim,
            dropout=dropout
        )

    def forward(self, x):
        x = x + self.attention(
            self.attention_norm(x)
        )

        x = x + self.feed_forward(
            self.feed_forward_norm(x)
        )

        return x