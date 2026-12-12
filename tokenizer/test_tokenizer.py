import os
import sys


TOKENIZER_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

sys.path.insert(
    0,
    TOKENIZER_DIR
)

from tokenizer import ZyrnexaTokenizer


texts = [
    "Zyrnexa is built from scratch.",
    "Python is a programming language.",
    "def hello_world():",
    "x = 10 + 20",
    "SELECT * FROM clients;",
]


tokenizer = ZyrnexaTokenizer(
    vocab_size=1000
)

tokenizer.train(
    texts
)


test_text = """
def hello_world():
    print("Hello Zyrnexa!")
"""


encoded = tokenizer.encode(
    test_text
)

decoded = tokenizer.decode(
    encoded
)


print("Original:")
print(test_text)

print()

print("Encoded:")
print(encoded)

print()

print("Token count:")
print(len(encoded))

print()

print("Decoded:")
print(decoded)

print()

print("Vocabulary size:")
print(
    len(tokenizer.token_to_id)
)

print()

print(
    "Round-trip successful:"
)

print(
    test_text == decoded
)