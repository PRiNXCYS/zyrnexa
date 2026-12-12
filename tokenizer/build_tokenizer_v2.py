from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TOKENIZER_DIR = PROJECT_ROOT / "tokenizer"
TRAIN_FILE = PROJECT_ROOT / "data" / "train" / "train.txt"

OUTPUT_FILE = TOKENIZER_DIR / "tokenizer_v2.json"

sys.path.insert(0, str(TOKENIZER_DIR))

from tokenizer import ZyrnexaTokenizer


VOCAB_SIZE = 1000


def main():

    print("=" * 50)
    print("ZYRNEXA TOKENIZER V2")
    print("=" * 50)

    print("\nLoading training dataset...")

    training_text = TRAIN_FILE.read_text(
        encoding="utf-8-sig"
    )

    print(
        f"Training characters: {len(training_text):,}"
    )

    print("\nTraining custom BPE tokenizer...")

    tokenizer = ZyrnexaTokenizer(
        vocab_size=VOCAB_SIZE
    )

    tokenizer.train([
        training_text
    ])

    print("\nTokenizer results:")

    print(
        f"Target vocabulary: {VOCAB_SIZE}"
    )

    print(
        f"Actual vocabulary: {tokenizer.get_vocab_size()}"
    )

    print(
        f"Learned merges: {len(tokenizer.merges)}"
    )

    print("\nTesting tokenizer...")

    test_text = """
def hello_world():
    print("Hello Zyrnexa!")
"""

    encoded = tokenizer.encode(test_text)
    decoded = tokenizer.decode(encoded)

    print(
        f"Original tokens: {len(test_text)} characters"
    )

    print(
        f"Encoded tokens: {len(encoded)}"
    )

    if decoded != test_text:
        raise RuntimeError(
            "Tokenizer round-trip test failed!"
        )

    print("Round-trip test: PASS")

    print("\nSaving tokenizer...")

    tokenizer.save(
        str(OUTPUT_FILE)
    )

    print(f"Saved: {OUTPUT_FILE}")

    print("\n" + "=" * 50)
    print("TOKENIZER V2 COMPLETE")
    print("=" * 50)


if __name__ == "__main__":
    main()