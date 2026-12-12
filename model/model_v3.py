import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from config_v3 import ZyrnexaConfigV3


class ZyrnexaEmbeddingV3(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.token_embedding = nn.Embedding(
            config.vocab_size,
            config.embedding_dim
        )

        self.position_embedding = nn.Embedding(
            config.context_length,
            config.embedding_dim
        )

    def forward(self, token_ids):
        batch_size, sequence_length = token_ids.shape

        positions = torch.arange(
            sequence_length,
            device=token_ids.device
        )

        positions = positions.unsqueeze(0).expand(
            batch_size,
            sequence_length
        )

        return (
            self.token_embedding(token_ids)
            + self.position_embedding(positions)
        )


class CausalSelfAttentionV3(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.embedding_dim = config.embedding_dim
        self.num_heads = config.num_heads
        self.head_dim = config.embedding_dim // config.num_heads

        self.query = nn.Linear(
            config.embedding_dim,
            config.embedding_dim
        )

        self.key = nn.Linear(
            config.embedding_dim,
            config.embedding_dim
        )

        self.value = nn.Linear(
            config.embedding_dim,
            config.embedding_dim
        )

        self.output = nn.Linear(
            config.embedding_dim,
            config.embedding_dim
        )

        self.attention_dropout = nn.Dropout(config.dropout)
        self.output_dropout = nn.Dropout(config.dropout)

        mask = torch.tril(
            torch.ones(
                config.context_length,
                config.context_length,
                dtype=torch.bool
            )
        )

        self.register_buffer(
            "causal_mask",
            mask.view(
                1,
                1,
                config.context_length,
                config.context_length
            )
        )

    def forward(self, x):
        batch_size, sequence_length, _ = x.shape

        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        q = q.view(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_dim
        ).transpose(1, 2)

        k = k.view(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_dim
        ).transpose(1, 2)

        v = v.view(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_dim
        ).transpose(1, 2)

        scores = (
            q @ k.transpose(-2, -1)
        ) / math.sqrt(self.head_dim)

        mask = self.causal_mask[
            :, :, :sequence_length, :sequence_length
        ]

        scores = scores.masked_fill(
            ~mask,
            float("-inf")
        )

        attention = F.softmax(scores, dim=-1)
        attention = self.attention_dropout(attention)

        output = attention @ v

        output = output.transpose(1, 2).contiguous().view(
            batch_size,
            sequence_length,
            self.embedding_dim
        )

        return self.output_dropout(self.output(output))


class FeedForwardV3(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(
                config.embedding_dim,
                config.feed_forward_dim
            ),
            nn.GELU(),
            nn.Linear(
                config.feed_forward_dim,
                config.embedding_dim
            ),
            nn.Dropout(config.dropout)
        )

    def forward(self, x):
        return self.network(x)


class TransformerBlockV3(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.attention_norm = nn.LayerNorm(
            config.embedding_dim
        )

        self.attention = CausalSelfAttentionV3(config)

        self.feed_forward_norm = nn.LayerNorm(
            config.embedding_dim
        )

        self.feed_forward = FeedForwardV3(config)

    def forward(self, x):
        x = x + self.attention(
            self.attention_norm(x)
        )

        x = x + self.feed_forward(
            self.feed_forward_norm(x)
        )

        return x


class ZyrnexaModelV3(nn.Module):
    def __init__(self, config=None):
        super().__init__()

        self.config = config or ZyrnexaConfigV3()

        self.embedding = ZyrnexaEmbeddingV3(self.config)

        self.transformer_blocks = nn.ModuleList([
            TransformerBlockV3(self.config)
            for _ in range(self.config.num_layers)
        ])

        self.final_norm = nn.LayerNorm(
            self.config.embedding_dim
        )

        self.lm_head = nn.Linear(
            self.config.embedding_dim,
            self.config.vocab_size,
            bias=False
        )

        self.apply(self._initialize_weights)

    @staticmethod
    def _initialize_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, token_ids):
        if token_ids.ndim != 2:
            raise ValueError(
                "Input must have shape [batch_size, sequence_length]."
            )

        if token_ids.shape[1] > self.config.context_length:
            raise ValueError(
                "Input sequence exceeds configured context length."
            )

        x = self.embedding(token_ids)

        for block in self.transformer_blocks:
            x = block(x)

        x = self.final_norm(x)

        return self.lm_head(x)

    def count_parameters(self):
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )