import torch

from config import ZyrnexaConfig
from model import ZyrnexaModel


config = ZyrnexaConfig()

model = ZyrnexaModel(config)


batch_size = 1
sequence_length = 8


token_ids = torch.randint(
    low=0,
    high=config.vocab_size,
    size=(batch_size, sequence_length)
)


logits = model(token_ids)


print("Token input shape:")
print(token_ids.shape)

print()

print("Model output shape:")
print(logits.shape)

print()

print("Expected output shape:")
print(
    batch_size,
    sequence_length,
    config.vocab_size
)

print()

print("Parameters:")
print(
    sum(
        parameter.numel()
        for parameter in model.parameters()
    )
)

print()

print("Output contains NaN:")
print(torch.isnan(logits).any().item())