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


TOKENIZER_PATH = os.path.join(
    TOKENIZER_DIR,
    "tokenizer.json"
)


print("Loading saved ZYRNEXA tokenizer...")
print()

tokenizer = ZyrnexaTokenizer.load(
    TOKENIZER_PATH
)

print("Loaded vocabulary:")
print(
    len(tokenizer.token_to_id)
)

print()

print("Loaded merges:")
print(
    len(tokenizer.merges)
)

print()

test_text = (
    'def hello_world():\n'
    '    print("Hello Zyrnexa!")'
)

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

print("Decoded:")
print(decoded)

print()

print("Round trip:")
print(
    test_text == decoded
)

print()

if test_text == decoded:
    print(
        "SAVED TOKENIZER TEST: PASS"
    )
else:
    print(
        "SAVED TOKENIZER TEST: FAIL"
    )