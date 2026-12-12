import json
import os
from collections import Counter


class ZyrnexaTokenizer:
    """
    Byte-level BPE tokenizer implemented from scratch.

    Token IDs:
        0-3   = special tokens
        4-259 = raw UTF-8 byte tokens
        260+  = learned BPE merge tokens
    """

    def __init__(self, vocab_size=8000):
        self.vocab_size = vocab_size

        self.special_tokens = {
            "<PAD>": 0,
            "<UNK>": 1,
            "<BOS>": 2,
            "<EOS>": 3,
        }

        self.token_to_id = dict(self.special_tokens)

        self.id_to_token = {
            token_id: token
            for token, token_id in self.token_to_id.items()
        }

        self.byte_offset = len(self.special_tokens)

        self.merges = []

        self._initialize_byte_vocab()

    # --------------------------------------------------
    # Byte vocabulary
    # --------------------------------------------------

    def _initialize_byte_vocab(self):

        for byte_value in range(256):

            token = f"<BYTE_{byte_value}>"

            token_id = (
                self.byte_offset
                + byte_value
            )

            self.token_to_id[token] = token_id
            self.id_to_token[token_id] = token

    # --------------------------------------------------
    # Text -> bytes
    # --------------------------------------------------

    def _text_to_bytes(self, text):

        return list(
            text.encode("utf-8")
        )

    # --------------------------------------------------
    # Count adjacent pairs
    # --------------------------------------------------

    def _get_pair_counts(self, sequences):

        counts = Counter()

        for sequence in sequences:

            for i in range(
                len(sequence) - 1
            ):

                pair = (
                    sequence[i],
                    sequence[i + 1]
                )

                counts[pair] += 1

        return counts

    # --------------------------------------------------
    # Merge one pair
    # --------------------------------------------------

    def _merge_pair(
        self,
        sequence,
        pair,
        new_token
    ):

        result = []

        i = 0

        while i < len(sequence):

            if (
                i < len(sequence) - 1
                and sequence[i] == pair[0]
                and sequence[i + 1] == pair[1]
            ):

                result.append(
                    new_token
                )

                i += 2

            else:

                result.append(
                    sequence[i]
                )

                i += 1

        return result

    # --------------------------------------------------
    # Train BPE
    # --------------------------------------------------

    def train(self, texts):

        sequences = []

        for text in texts:

            byte_sequence = (
                self._text_to_bytes(text)
            )

            sequence = [
                self.byte_offset + value
                for value in byte_sequence
            ]

            sequences.append(sequence)

        next_token_id = (
            self.byte_offset + 256
        )

        max_merges = (
            self.vocab_size
            - next_token_id
        )

        for _ in range(max_merges):

            pair_counts = (
                self._get_pair_counts(
                    sequences
                )
            )

            if not pair_counts:
                break

            pair, frequency = (
                pair_counts.most_common(1)[0]
            )

            if frequency < 2:
                break

            new_token = next_token_id

            token_name = (
                f"<MERGE_{new_token}>"
            )

            self.token_to_id[
                token_name
            ] = new_token

            self.id_to_token[
                new_token
            ] = token_name

            self.merges.append(
                [
                    pair[0],
                    pair[1]
                ]
            )

            sequences = [
                self._merge_pair(
                    sequence,
                    pair,
                    new_token
                )
                for sequence in sequences
            ]

            next_token_id += 1

    # --------------------------------------------------
    # Encode
    # --------------------------------------------------

    def encode(self, text):

        sequence = [
            self.byte_offset + value
            for value in self._text_to_bytes(text)
        ]

        for merge_index, pair in enumerate(
            self.merges
        ):

            merge_token_id = (
                self.byte_offset
                + 256
                + merge_index
            )

            sequence = self._merge_pair(
                sequence,
                tuple(pair),
                merge_token_id
            )

        return sequence

    # --------------------------------------------------
    # Decode
    # --------------------------------------------------

    def decode(self, token_ids):

        byte_values = []

        for token_id in token_ids:

            # Raw byte
            if (
                self.byte_offset
                <= token_id
                < self.byte_offset + 256
            ):

                byte_values.append(
                    token_id
                    - self.byte_offset
                )

            # BPE merge token
            elif token_id >= (
                self.byte_offset + 256
            ):

                merge_index = (
                    token_id
                    - self.byte_offset
                    - 256
                )

                if (
                    0 <= merge_index
                    < len(self.merges)
                ):

                    self._expand_merge(
                        merge_index,
                        byte_values
                    )

        try:

            return bytes(
                byte_values
            ).decode(
                "utf-8"
            )

        except UnicodeDecodeError:

            return bytes(
                byte_values
            ).decode(
                "utf-8",
                errors="replace"
            )

    # --------------------------------------------------
    # Recursively expand BPE token
    # --------------------------------------------------

    def _expand_merge(
        self,
        merge_index,
        output
    ):

        pair = self.merges[
            merge_index
        ]

        for token in pair:

            # Raw byte
            if token < (
                self.byte_offset + 256
            ):

                output.append(
                    token
                    - self.byte_offset
                )

            # Another merge token
            else:

                nested_index = (
                    token
                    - self.byte_offset
                    - 256
                )

                self._expand_merge(
                    nested_index,
                    output
                )

    # --------------------------------------------------
    # Vocabulary size
    # --------------------------------------------------

    def get_vocab_size(self):

        return (
            len(self.token_to_id)
        )

    # --------------------------------------------------
    # Save
    # --------------------------------------------------

    def save(self, path):

        directory = (
            os.path.dirname(path)
        )

        if directory:

            os.makedirs(
                directory,
                exist_ok=True
            )

        data = {
            "vocab_size": self.vocab_size,
            "special_tokens": self.special_tokens,
            "merges": self.merges,
        }

        with open(
            path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                data,
                file,
                indent=2
            )

    # --------------------------------------------------
    # Load
    # --------------------------------------------------

    @classmethod
    def load(cls, path):

        with open(
            path,
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        tokenizer = cls(
            vocab_size=data[
                "vocab_size"
            ]
        )

        tokenizer.special_tokens = {
            token: int(token_id)
            for token, token_id
            in data["special_tokens"].items()
        }

        tokenizer.token_to_id = dict(
            tokenizer.special_tokens
        )

        tokenizer.id_to_token = {
            token_id: token
            for token, token_id
            in tokenizer.token_to_id.items()
        }

        tokenizer._initialize_byte_vocab()

        tokenizer.merges = [
            [
                int(pair[0]),
                int(pair[1])
            ]
            for pair in data["merges"]
        ]

        # Reconstruct learned merge tokens.
        for merge_index in range(
            len(tokenizer.merges)
        ):

            token_id = (
                tokenizer.byte_offset
                + 256
                + merge_index
            )

            token_name = (
                f"<MERGE_{token_id}>"
            )

            tokenizer.token_to_id[
                token_name
            ] = token_id

            tokenizer.id_to_token[
                token_id
            ] = token_name

        return tokenizer