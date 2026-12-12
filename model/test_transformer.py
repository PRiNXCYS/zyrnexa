import torch

from transformer import TransformerBlock


batch_size = 1
sequence_length = 8
embedding_dim = 128
num_heads = 4
context_length = 256
feed_forward_dim = 512


x = torch.randn(
    batch_size,
    sequence_length,
    embedding_dim
)


block = TransformerBlock(
    embedding_dim=embedding_dim,
    num_heads=num_heads,
    context_length=context_length,
    feed_forward_dim=feed_forward_dim
)


output = block(x)


print("Input shape:")
print(x.shape)

print()

print("Output shape:")
print(output.shape)

print()

print("Output contains NaN:")
print(torch.isnan(output).any().item())