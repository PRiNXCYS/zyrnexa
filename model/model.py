import torch
import torch.nn as nn

from config import ZyrnexaConfig
from embeddings import ZyrnexaEmbedding
from transformer import TransformerBlock


class ZyrnexaModel(nn.Module):
    def __init__(self, config: ZyrnexaConfig):
        super().__init__()

        self.config = config

        self.embedding = ZyrnexaEmbedding(
            vocab_size=config.vocab_size,
            context_length=config.context_length,
            embedding_dim=config.embedding_dim
        )

        self.transformer_blocks = nn.ModuleList(
            [
                TransformerBlock(
                    embedding_dim=config.embedding_dim,
                    num_heads=config.num_heads,
                    context_length=config.context_length,
                    feed_forward_dim=config.feed_forward_dim,
                    dropout=config.dropout
                )
                for _ in range(config.num_layers)
            ]
        )

        self.final_norm = nn.LayerNorm(
            config.embedding_dim
        )

        self.lm_head = nn.Linear(
            config.embedding_dim,
            config.vocab_size,
            bias=False
        )

    def forward(self, token_ids):
        x = self.embedding(token_ids)

        for block in self.transformer_blocks:
            x = block(x)

        x = self.final_norm(x)

        logits = self.lm_head(x)

        return logits