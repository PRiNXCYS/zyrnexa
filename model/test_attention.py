import torch

from attention import CausalSelfAttention


batch_size = 1
sequence_length = 8
embedding_dim = 128
num_heads = 4
context_length = 256


x = torch.randn(
    batch_size,
    sequence_length,
    embedding_dim
)


attention = CausalSelfAttention(
    embedding_dim=embedding_dim,
    num_heads=num_heads,
    context_length=context_length
)


output = attention(x)


print("Input shape:")
print(x.shape)

print()

print("Output shape:")
print(output.shape)