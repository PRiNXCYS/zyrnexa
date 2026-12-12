import os
import sys

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


# --------------------------------------------------
# Project paths
# --------------------------------------------------

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_DIR = os.path.join(
    PROJECT_ROOT,
    "model"
)

TRAINING_DIR = os.path.join(
    PROJECT_ROOT,
    "training"
)

TOKENIZER_DIR = os.path.join(
    PROJECT_ROOT,
    "tokenizer"
)

sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, TRAINING_DIR)
sys.path.insert(0, TOKENIZER_DIR)


from config import ZyrnexaConfig
from model import ZyrnexaModel
from dataset import LanguageModelDataset
from checkpoint import save_checkpoint
from tokenizer import ZyrnexaTokenizer


def main():

    print("Starting ZYRNEXA training...")
    print()

    # --------------------------------------------------
    # Device
    # --------------------------------------------------

    device = torch.device("cpu")

    print("Device:")
    print(device)
    print()

    # --------------------------------------------------
    # Configuration
    # --------------------------------------------------

    config = ZyrnexaConfig()

    # --------------------------------------------------
    # Load persistent tokenizer
    # --------------------------------------------------

    tokenizer_path = os.path.join(
        TOKENIZER_DIR,
        "tokenizer.json"
    )

    tokenizer = ZyrnexaTokenizer.load(
        tokenizer_path
    )

    print("Tokenizer loaded:")
    print(tokenizer_path)
    print()

    print("Tokenizer vocabulary:")
    print(len(tokenizer.token_to_id))
    print()

    # --------------------------------------------------
    # Model
    # --------------------------------------------------

    model = ZyrnexaModel(config)
    model.to(device)

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("Model parameters:")
    print(parameter_count)
    print()

    # --------------------------------------------------
    # Training text
    # --------------------------------------------------

    text = """
    Zyrnexa is a language model built from scratch.
    Zyrnexa learns by predicting the next token.
    Python is a programming language.
    Software is built from code.
    Code can solve problems.
    Machine learning uses data to train models.
    Artificial intelligence can process information.
    """

    # --------------------------------------------------
    # Encode using the persistent tokenizer
    # --------------------------------------------------

    token_ids = tokenizer.encode(
        text
    )

    print("Training tokens:")
    print(len(token_ids))
    print()

    if max(token_ids) >= config.vocab_size:
        raise ValueError(
            "Tokenizer contains token IDs outside the model vocabulary."
        )

    # --------------------------------------------------
    # Dataset
    # --------------------------------------------------

    context_length = min(
        16,
        len(token_ids) - 1
    )

    if context_length < 2:
        raise ValueError(
            "Not enough training tokens."
        )

    dataset = LanguageModelDataset(
        token_ids=token_ids,
        context_length=context_length
    )

    print("Context length:")
    print(context_length)
    print()

    print("Training examples:")
    print(len(dataset))
    print()

    # --------------------------------------------------
    # DataLoader
    # --------------------------------------------------

    dataloader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=True
    )

    # --------------------------------------------------
    # Optimizer
    # --------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001
    )

    # --------------------------------------------------
    # Training settings
    # --------------------------------------------------

    epochs = 20

    model.train()

    print("Beginning training...")
    print()

    # --------------------------------------------------
    # Training loop
    # --------------------------------------------------

    for epoch in range(epochs):

        total_loss = 0.0

        for inputs, targets in dataloader:

            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()

            logits = model(
                inputs
            )

            loss = F.cross_entropy(
                logits.reshape(
                    -1,
                    config.vocab_size
                ),
                targets.reshape(-1)
            )

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

        average_loss = (
            total_loss / len(dataloader)
        )

        print(
            f"Epoch {epoch + 1:02d}/{epochs} "
            f"- Loss: {average_loss:.4f}"
        )

    # --------------------------------------------------
    # Save checkpoint
    # --------------------------------------------------

    checkpoint_path = os.path.join(
        PROJECT_ROOT,
        "checkpoints",
        "zyrnexa_test.pt"
    )

    save_checkpoint(
        model=model,
        optimizer=optimizer,
        epoch=epochs,
        loss=average_loss,
        path=checkpoint_path
    )

    print()
    print("Training complete.")
    print()

    print("ZYRNEXA checkpoint:")
    print(checkpoint_path)


if __name__ == "__main__":
    main()