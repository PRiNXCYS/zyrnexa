import torch.nn as nn


class FeedForward(nn.Module):
    def __init__(
        self,
        embedding_dim,
        feed_forward_dim,
        dropout=0.0
    ):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(
                embedding_dim,
                feed_forward_dim
            ),

            nn.GELU(),

            nn.Linear(
                feed_forward_dim,
                embedding_dim
            ),

            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.network(x)