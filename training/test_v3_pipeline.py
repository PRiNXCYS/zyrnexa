import sys
from pathlib import Path

import torch
import torch.nn.functional as F


PROJECT_ROOT = Path(r"C:\AI\ZYRNEXA")

sys.path.insert(
    0,
    str(PROJECT_ROOT / "tokenizer")
)

sys.path.insert(
    0,
    str(PROJECT_ROOT / "model")
)

sys.path.insert(
    0,
    str(PROJECT_ROOT / "training")
)

from tokenizer_v3 import ZyrnexaTokenizerV3
from config_v3 import ZyrnexaConfigV3
from model_v3 import ZyrnexaModelV3
from dataset_v3 import (
    load_documents,
    tokenize_documents,
    LanguageModelDatasetV3
)


def main():
    torch.manual_seed(42)

    device = torch.device("cpu")

    print("=" * 60)
    print("ZYRNEXA V3 PIPELINE TEST")
    print("=" * 60)

    tokenizer_path = (
        PROJECT_ROOT
        / "tokenizer"
        / "tokenizer_v3.json"
    )

    train_dir = (
        PROJECT_ROOT
        / "data"
        / "v3"
        / "train"
    )

    print("\n[1] Loading tokenizer...")

    tokenizer = ZyrnexaTokenizerV3.load(
        tokenizer_path
    )

    print(f"Vocabulary: {len(tokenizer.vocab)}")

    if len(tokenizer.vocab) != 4000:
        raise RuntimeError("Unexpected V3 vocabulary size.")

    print("\n[2] Loading training documents...")

    documents = load_documents(train_dir)

    print(f"Documents: {len(documents)}")

    print("\n[3] Tokenizing documents...")

    token_ids = tokenize_documents(
        documents,
        tokenizer
    )

    print(f"Total tokens: {len(token_ids):,}")
    print(f"Maximum token ID: {max(token_ids)}")

    print("\n[4] Creating dataset...")

    config = ZyrnexaConfigV3()

    dataset = LanguageModelDatasetV3(
        token_ids=token_ids,
        context_length=config.context_length
    )

    print(f"Dataset samples: {len(dataset):,}")

    x, y = dataset[0]

    print(f"Input shape: {tuple(x.shape)}")
    print(f"Target shape: {tuple(y.shape)}")

    print("\n[5] Initializing V3 Transformer...")

    model = ZyrnexaModelV3(config).to(device)

    print(
        f"Parameters: {model.count_parameters():,}"
    )

    batch_x = x.unsqueeze(0).to(device)
    batch_y = y.unsqueeze(0).to(device)

    print("\n[6] Running forward pass...")

    model.train()

    logits = model(batch_x)

    print(f"Logits shape: {tuple(logits.shape)}")

    expected_shape = (
        1,
        config.context_length,
        config.vocab_size
    )

    if tuple(logits.shape) != expected_shape:
        raise RuntimeError(
            f"Unexpected output shape: {tuple(logits.shape)}"
        )

    print("\n[7] Calculating training loss...")

    loss = F.cross_entropy(
        logits.reshape(-1, config.vocab_size),
        batch_y.reshape(-1)
    )

    print(f"Initial loss: {loss.item():.6f}")

    if not torch.isfinite(loss):
        raise RuntimeError("Loss is not finite.")

    print("\n[8] Testing backpropagation...")

    loss.backward()

    gradients_found = any(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )

    if not gradients_found:
        raise RuntimeError("No valid gradients found.")

    print("Backpropagation successful.")

    print("\n" + "=" * 60)
    print("ZYRNEXA V3 PIPELINE TEST PASSED")
    print("=" * 60)

    print("Tokenizer: PASS")
    print("Dataset: PASS")
    print("Transformer: PASS")
    print("Forward pass: PASS")
    print("Loss calculation: PASS")
    print("Backpropagation: PASS")


if __name__ == "__main__":
    main()