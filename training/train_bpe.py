import os
import sys
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

MODEL_DIR = os.path.join(PROJECT_ROOT, "model")
TOKENIZER_DIR = os.path.join(PROJECT_ROOT, "tokenizer")
TRAINING_DIR = os.path.join(PROJECT_ROOT, "training")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")

sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, TOKENIZER_DIR)
sys.path.insert(0, TRAINING_DIR)

from config import ZyrnexaConfig
from model import ZyrnexaModel
from tokenizer import ZyrnexaTokenizer
from dataset import LanguageModelDataset


TOKENIZER_PATH = os.path.join(
    TOKENIZER_DIR,
    "tokenizer.json"
)

CHECKPOINT_PATH = os.path.join(
    CHECKPOINT_DIR,
    "zyrnexa_bpe_v1.pt"
)

BEST_CHECKPOINT_PATH = os.path.join(
    CHECKPOINT_DIR,
    "zyrnexa_bpe_best.pt"
)

# --------------------------------------------------
# TRAINING SETTINGS
# --------------------------------------------------

EPOCHS = 10

BATCH_SIZE = 8

LEARNING_RATE = 0.001

CONTEXT_LENGTH = 64


TRAINING_TEXT = """
Zyrnexa is a language model built completely from scratch.
Zyrnexa learns by predicting the next token.
Zyrnexa uses a custom byte pair encoding tokenizer.

Python is a programming language.
Software is built from code.
Code can solve problems.
Machine learning uses data to train models.
Artificial intelligence can process information.
A computer program is made from instructions.

Variables store data.
Functions perform operations.
Classes define objects and behavior.

A database stores structured information.
SQL is used to work with databases.
Web applications use frontend and backend systems.

Security is important when building software.
Secure software validates input and protects data.
Programming requires logic and careful reasoning.

def hello_world():
    print("Hello Zyrnexa!")

def add_numbers(a, b):
    return a + b

x = 10
y = 20
result = add_numbers(x, y)

SELECT * FROM clients;
SELECT id, customer_name FROM clients;
SELECT * FROM billing;

ZYRNEXA is trained from randomly initialized weights.
ZYRNEXA does not use a pretrained language model.
The model learns from its training data through gradient descent.
"""


def save_checkpoint(
    model,
    optimizer,
    epoch,
    loss,
    path
):
    os.makedirs(
        os.path.dirname(path),
        exist_ok=True
    )

    checkpoint = {
        "epoch": epoch,
        "loss": loss,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }

    torch.save(
        checkpoint,
        path
    )


def main():

    print("=" * 50)
    print("ZYRNEXA BPE TRAINING")
    print("=" * 50)
    print()

    print("Loading tokenizer...")

    tokenizer = ZyrnexaTokenizer.load(
        TOKENIZER_PATH
    )

    vocab_size = tokenizer.get_vocab_size()

    print(
        f"Tokenizer vocabulary: {vocab_size}"
    )

    print(
        f"BPE merges: {len(tokenizer.merges)}"
    )

    print()

    token_ids = tokenizer.encode(
        TRAINING_TEXT
    )

    print(
        f"Training tokens: {len(token_ids)}"
    )

    print()

    config = ZyrnexaConfig(
        vocab_size=vocab_size,
        context_length=CONTEXT_LENGTH
    )

    print("Model configuration:")

    print(
        f"Vocabulary size: {config.vocab_size}"
    )

    print(
        f"Context length: {config.context_length}"
    )

    print(
        f"Embedding dimension: {config.embedding_dim}"
    )

    print(
        f"Transformer layers: {config.num_layers}"
    )

    print(
        f"Attention heads: {config.num_heads}"
    )

    print(
        f"Feed-forward dimension: {config.feed_forward_dim}"
    )

    print()

    dataset = LanguageModelDataset(
        token_ids=token_ids,
        context_length=config.context_length
    )

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    print(
        f"Dataset samples: {len(dataset)}"
    )

    print(
        f"Batch size: {BATCH_SIZE}"
    )

    print(
        f"Batches per epoch: {len(dataloader)}"
    )

    print()

    model = ZyrnexaModel(
        config
    )

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(
        f"Model parameters: {parameter_count:,}"
    )

    print()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    loss_function = nn.CrossEntropyLoss()

    print("Starting training...")
    print()

    best_loss = float("inf")

    model.train()

    for epoch in range(EPOCHS):

        epoch_start = time.time()

        total_loss = 0.0

        for batch_number, (x, y) in enumerate(
            dataloader,
            start=1
        ):

            optimizer.zero_grad()

            logits = model(x)

            loss = loss_function(
                logits.reshape(
                    -1,
                    config.vocab_size
                ),
                y.reshape(-1)
            )

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

        average_loss = (
            total_loss
            / len(dataloader)
        )

        epoch_time = (
            time.time()
            - epoch_start
        )

        print(
            f"Epoch {epoch + 1:03d}/{EPOCHS} "
            f"| Loss: {average_loss:.4f} "
            f"| Time: {epoch_time:.1f}s"
        )

        # Save latest checkpoint
        save_checkpoint(
            model=model,
            optimizer=optimizer,
            epoch=epoch + 1,
            loss=average_loss,
            path=CHECKPOINT_PATH
        )

        print(
            f"  Checkpoint saved: "
            f"zyrnexa_bpe_v1.pt"
        )

        # Save best checkpoint
        if average_loss < best_loss:

            best_loss = average_loss

            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch + 1,
                loss=average_loss,
                path=BEST_CHECKPOINT_PATH
            )

            print(
                f"  New best checkpoint saved!"
            )

        print()

    print("=" * 50)
    print("TRAINING COMPLETE")
    print("=" * 50)
    print()

    print(
        f"Final loss: {average_loss:.4f}"
    )

    print(
        f"Best loss: {best_loss:.4f}"
    )

    print()

    print(
        "Latest checkpoint:"
    )

    print(
        CHECKPOINT_PATH
    )

    print()

    print(
        "Best checkpoint:"
    )

    print(
        BEST_CHECKPOINT_PATH
    )


if __name__ == "__main__":
    main()