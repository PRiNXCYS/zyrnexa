
import json
import sys
from collections import Counter
from pathlib import Path


class ZyrnexaTokenizerV3:
    """
    ZYRNEXA V3 byte-level BPE tokenizer.

    Trained from scratch using the ZYRNEXA V3 training corpus.
    """

    PAD_ID = 0
    UNK_ID = 1
    BOS_ID = 2
    EOS_ID = 3

    SPECIAL_TOKENS = {
        "<PAD>": PAD_ID,
        "<UNK>": UNK_ID,
        "<BOS>": BOS_ID,
        "<EOS>": EOS_ID,
    }

    BYTE_START = 4

    def __init__(self, vocab_size=4000):
        if vocab_size < 260:
            raise ValueError("Vocabulary size must be at least 260.")

        self.vocab_size = vocab_size
        self.vocab = {}
        self.merges = []

        self._initialize_base_vocab()

    def _initialize_base_vocab(self):
        self.vocab = dict(self.SPECIAL_TOKENS)

        for i in range(256):
            self.vocab[f"<BYTE_{i}>"] = self.BYTE_START + i

    def _byte_sequence(self, text):
        return [
            self.BYTE_START + byte
            for byte in text.encode("utf-8")
        ]

    def _count_pairs(self, sequences):
        counts = Counter()

        for sequence in sequences:
            for i in range(len(sequence) - 1):
                counts[(sequence[i], sequence[i + 1])] += 1

        return counts

    def _merge_pair(self, sequences, pair, new_id):
        left, right = pair
        merged_sequences = []

        for sequence in sequences:
            result = []
            i = 0

            while i < len(sequence):
                if (
                    i + 1 < len(sequence)
                    and sequence[i] == left
                    and sequence[i + 1] == right
                ):
                    result.append(new_id)
                    i += 2
                else:
                    result.append(sequence[i])
                    i += 1

            merged_sequences.append(result)

        return merged_sequences

    def train(self, texts):
        print("=" * 60)
        print("ZYRNEXA V3 TOKENIZER TRAINING")
        print("=" * 60)

        if not texts:
            raise ValueError("No training texts provided.")

        sequences = []
        total_bytes = 0

        for text in texts:
            sequence = self._byte_sequence(text)

            if sequence:
                sequences.append(sequence)
                total_bytes += len(text.encode("utf-8"))

        print(f"Training documents : {len(texts)}")
        print(f"UTF-8 bytes        : {total_bytes:,}")
        print(f"Initial vocabulary : {len(self.vocab)}")
        print(f"Target vocabulary  : {self.vocab_size}")
        print()

        next_id = max(self.vocab.values()) + 1
        merge_number = 0

        while len(self.vocab) < self.vocab_size:
            pair_counts = self._count_pairs(sequences)

            if not pair_counts:
                break

            best_pair, frequency = pair_counts.most_common(1)[0]

            if frequency < 2:
                break

            self.vocab[f"<MERGE_{merge_number}>"] = next_id

            self.merges.append({
                "left": best_pair[0],
                "right": best_pair[1],
                "id": next_id,
                "frequency": frequency,
            })

            sequences = self._merge_pair(
                sequences,
                best_pair,
                next_id
            )

            next_id += 1
            merge_number += 1

            if merge_number % 100 == 0:
                print(
                    f"Merge {merge_number:4d} | "
                    f"vocab={len(self.vocab):4d} | "
                    f"frequency={frequency}"
                )

        print()
        print("Tokenizer training complete.")
        print(f"Final vocabulary  : {len(self.vocab)}")
        print(f"Learned merges    : {len(self.merges)}")

        if len(self.vocab) < self.vocab_size:
            print(
                "Note: Not enough repeated pairs remained "
                "to reach the target vocabulary."
            )

    def _apply_merges(self, token_ids):
        result = list(token_ids)

        for merge in self.merges:
            left = int(merge["left"])
            right = int(merge["right"])
            new_id = int(merge["id"])

            merged = []
            i = 0

            while i < len(result):
                if (
                    i + 1 < len(result)
                    and result[i] == left
                    and result[i + 1] == right
                ):
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(result[i])
                    i += 1

            result = merged

        return result

    def encode(self, text, add_bos=False, add_eos=False):
        token_ids = self._byte_sequence(text)
        token_ids = self._apply_merges(token_ids)

        if add_bos:
            token_ids.insert(0, self.BOS_ID)

        if add_eos:
            token_ids.append(self.EOS_ID)

        return token_ids

    def decode(self, token_ids):
        byte_values = []

        merge_map = {
            int(merge["id"]): (
                int(merge["left"]),
                int(merge["right"])
            )
            for merge in self.merges
        }

        for token_id in token_ids:
            token_id = int(token_id)

            if token_id in (
                self.PAD_ID,
                self.UNK_ID,
                self.BOS_ID,
                self.EOS_ID
            ):
                continue

            stack = [token_id]

            while stack:
                current_id = stack.pop()

                if current_id in merge_map:
                    left, right = merge_map[current_id]

                    stack.append(right)
                    stack.append(left)

                elif self.BYTE_START <= current_id < self.BYTE_START + 256:
                    byte_values.append(
                        current_id - self.BYTE_START
                    )

                else:
                    raise ValueError(
                        f"Unknown token ID: {current_id}"
                    )

        return bytes(byte_values).decode(
            "utf-8",
            errors="replace"
        )

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "version": "v3",
            "type": "byte_level_bpe",
            "vocab_size_target": self.vocab_size,
            "vocab_size_actual": len(self.vocab),
            "special_tokens": self.SPECIAL_TOKENS,
            "vocab": self.vocab,
            "merges": self.merges
        }

        with path.open("w", encoding="utf-8") as file:
            json.dump(
                data,
                file,
                indent=2,
                ensure_ascii=False
            )

    @classmethod
    def load(cls, path):
        path = Path(path)

        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        tokenizer = cls(
            vocab_size=data["vocab_size_target"]
        )

        tokenizer.vocab = {
            key: int(value)
            for key, value in data["vocab"].items()
        }

        tokenizer.merges = data["merges"]

        return tokenizer


def load_training_texts(data_dir):
    data_dir = Path(data_dir)

    extensions = {
        ".txt",
        ".md",
        ".py",
        ".js",
        ".jsx",
        ".ts",
        ".tsx",
        ".sql",
        ".html",
        ".css"
    }

    texts = []

    for path in sorted(data_dir.rglob("*")):
        if not path.is_file():
            continue

        if path.suffix.lower() not in extensions:
            continue

        try:
            text = path.read_text(
                encoding="utf-8",
                errors="replace"
            )
        except Exception as exc:
            print(f"Skipping {path}: {exc}")
            continue

        if text.strip():
            texts.append(text)

    return texts


def validate_tokenizer(tokenizer):
    samples = [
        "Hello, ZYRNEXA!",
        "def calculate_total(price, tax):\n    return price + tax",
        "SELECT * FROM clients WHERE account_status = 'active';",
        "HTTP requests use methods such as GET and POST.",
        "Security requires authentication and authorization.",
        "Unicode test: café, 日本語, and 🚀",
        "class TransformerBlock:\n    pass",
    ]

    print()
    print("=" * 60)
    print("ZYRNEXA V3 TOKENIZER VALIDATION")
    print("=" * 60)

    for sample in samples:
        tokens = tokenizer.encode(sample)
        decoded = tokenizer.decode(tokens)

        passed = sample == decoded

        print()
        print("Original:", repr(sample))
        print("Token count:", len(tokens))
        print("Decoded:", repr(decoded))
        print("PASS:", passed)

        if not passed:
            raise RuntimeError(
                "Tokenizer validation failed."
            )

    print()
    print("ALL TOKENIZER TESTS PASSED")


def main():
    project_root = Path(r"C:\AI\ZYRNEXA")

    train_dir = project_root / "data" / "v3" / "train"

    output_path = (
        project_root
        / "tokenizer"
        / "tokenizer_v3.json"
    )

    if not train_dir.exists():
        print(f"ERROR: Training directory not found: {train_dir}")
        sys.exit(1)

    texts = load_training_texts(train_dir)

    if not texts:
        print("ERROR: No training documents found.")
        sys.exit(1)

    tokenizer = ZyrnexaTokenizerV3(vocab_size=4000)

    tokenizer.train(texts)

    # Validate before saving the new tokenizer.
    validate_tokenizer(tokenizer)

    tokenizer.save(output_path)

    # Validate the saved artifact as well.
    loaded_tokenizer = ZyrnexaTokenizerV3.load(output_path)
    validate_tokenizer(loaded_tokenizer)

    print()
    print("=" * 60)
    print("ZYRNEXA V3 TOKENIZER SAVED SUCCESSFULLY")
    print("=" * 60)
    print(f"Output: {output_path}")
    print(f"Vocabulary: {len(tokenizer.vocab)}")
    print(f"Merges: {len(tokenizer.merges)}")


if __name__ == "__main__":
    main()
