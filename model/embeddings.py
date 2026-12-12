
import torch
import torch.nn as nn


class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim
        )

    def forward(self, token_ids):
        return self.embedding(token_ids)


class PositionalEmbedding(nn.Module):
    def __init__(self, context_length, embedding_dim):
        super().__init__()

        self.embedding = nn.Embedding(
            context_length,
            embedding_dim
        )

    def forward(self, token_ids):
        batch_size, sequence_length = token_ids.shape

        positions = torch.arange(
            sequence_length,
            device=token_ids.device
        )

        positions = positions.unsqueeze(0)

        return self.embedding(positions)


class ZyrnexaEmbedding(nn.Module):
    def __init__(
        self,
        vocab_size,
        context_length,
        embedding_dim
    ):
        super().__init__()

        self.token = TokenEmbedding(
            vocab_size,
            embedding_dim
        )

        self.position = PositionalEmbedding(
            context_length,
            embedding_dim
        )

    def forward(self, token_ids):
        token_embeddings = self.token(token_ids)
        position_embeddings = self.position(token_ids)

        return token_embeddings + position_embeddings