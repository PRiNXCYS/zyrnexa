from pathlib import Path

import torch
from torch.utils.data import Dataset


SUPPORTED_EXTENSIONS = {
    ".txt", ".md", ".py", ".js", ".jsx",
    ".ts", ".tsx", ".sql", ".html", ".css"
}


def load_documents(directory):
    directory = Path(directory)

    if not directory.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {directory}"
        )

    documents = []

    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue

        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        text = path.read_text(
            encoding="utf-8",
            errors="replace"
        )

        if text.strip():
            documents.append(text)

    return documents


def tokenize_documents(documents, tokenizer):
    token_ids = []

    for document in documents:
        encoded = tokenizer.encode(
            document,
            add_bos=True,
            add_eos=True
        )

        token_ids.extend(encoded)

    if not token_ids:
        raise ValueError("No tokens were generated.")

    maximum_id = max(token_ids)

    if maximum_id >= len(tokenizer.vocab):
        raise ValueError(
            f"Token ID {maximum_id} exceeds tokenizer vocabulary."
        )

    return token_ids


class LanguageModelDatasetV3(Dataset):
    def __init__(
        self,
        token_ids,
        context_length=256,
        stride=None
    ):
        if context_length < 2:
            raise ValueError("Context length must be at least 2.")

        if stride is None:
            stride = context_length // 2

        if stride < 1:
            raise ValueError("Stride must be at least 1.")

        self.token_ids = torch.tensor(
            token_ids,
            dtype=torch.long
        )

        self.context_length = context_length
        self.stride = stride

        if len(self.token_ids) <= context_length:
            raise ValueError(
                "Not enough tokens for the requested context length."
            )

        self.sample_count = (
            len(self.token_ids) - context_length - 1
        ) // stride + 1

    def __len__(self):
        return self.sample_count

    def __getitem__(self, index):
        if index < 0 or index >= self.sample_count:
            raise IndexError("Dataset index out of range.")

        start = index * self.stride
        end = start + self.context_length

        x = self.token_ids[start:end]
        y = self.token_ids[start + 1:end + 1]

        return x, y