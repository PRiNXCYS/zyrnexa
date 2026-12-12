import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = PROJECT_ROOT / "model"
TOKENIZER_DIR = PROJECT_ROOT / "tokenizer"
TRAINING_DIR = PROJECT_ROOT / "training"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

TRAIN_FILE = PROJECT_ROOT / "data" / "train" / "train.txt"
VALIDATION_FILE = PROJECT_ROOT / "data" / "validation" / "validation.txt"

TOKENIZER_FILE = TOKENIZER_DIR / "tokenizer_v2.json"

LATEST_CHECKPOINT = CHECKPOINT_DIR / "zyrnexa_v2_latest.pt"
BEST_CHECKPOINT = CHECKPOINT_DIR / "zyrnexa_v2_best.pt"


sys.path.insert(0, str(MODEL_DIR))
sys.path.insert(0, str(TOKENIZER_DIR))
sys.path.insert(0, str(TRAINING_DIR))

from config import ZyrnexaConfig
from model import ZyrnexaModel
from tokenizer import ZyrnexaTokenizer
from dataset import LanguageModelDataset


# --------------------------------------------------
# TRAINING SETTINGS
# --------------------------------------------------

EPOCHS = 20
BATCH_SIZE = 8
LEARNING_RATE = 0.0005
CONTEXT_LENGTH = 64

RANDOM_SEED = 42


# --------------------------------------------------
# CHECKPOINT SAVING
# --------------------------------------------------

def save_checkpoint(
    model,
    optimizer,
    config,
    epoch,
    train_loss,
    validation_loss,
    path
):

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint = {
        "epoch": epoch,
        "train_loss": train_loss,
        "validation_loss": validation_loss,

        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),

        "config": {
            "vocab_size": config.vocab_size,
            "context_length": config.context_length,
            "embedding_dim": config.embedding_dim,
            "num_layers": config.num_layers,
            "num_heads": config.num_heads,
            "feed_forward_dim": config.feed_forward_dim,
            "dropout": config.dropout,
        },

        "tokenizer": "tokenizer_v2.json",
    }

    torch.save(
        checkpoint,
        path
    )


# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

def evaluate(
    model,
    dataloader,
    loss_function,
    device
):

    model.eval()

    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():

        for x, y in dataloader:

            x = x.to(device)
            y = y.to(device)

            logits = model(x)

            loss = loss_function(
                logits.reshape(
                    -1,
                    logits.size(-1)
                ),
                y.reshape(-1)
            )

            token_count = y.numel()

            total_loss += loss.item() * token_count
            total_tokens += token_count

    model.train()

    if total_tokens == 0:
        raise ValueError("Validation dataset is empty.")

    return total_loss / total_tokens


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    torch.manual_seed(RANDOM_SEED)

    device = torch.device("cpu")

    print("=" * 55)
    print("ZYRNEXA TRAINING V2")
    print("=" * 55)

    print()
    print(f"Device: {device}")

    # ----------------------------------------------
    # LOAD TOKENIZER
    # ----------------------------------------------

    print("\nLoading V2 tokenizer...")

    tokenizer = ZyrnexaTokenizer.load(
        str(TOKENIZER_FILE)
    )

    vocab_size = tokenizer.get_vocab_size()

    print(f"Vocabulary size: {vocab_size}")
    print(f"BPE merges: {len(tokenizer.merges)}")

    # ----------------------------------------------
    # LOAD TRAINING DATA
    # ----------------------------------------------

    print("\nLoading training dataset...")

    train_text = TRAIN_FILE.read_text(
        encoding="utf-8-sig"
    )

    validation_text = VALIDATION_FILE.read_text(
        encoding="utf-8-sig"
    )

    train_ids = tokenizer.encode(train_text)

    validation_ids = tokenizer.encode(validation_text)

    print(f"Training tokens: {len(train_ids)}")
    print(f"Validation tokens: {len(validation_ids)}")

    # ----------------------------------------------
    # MODEL CONFIGURATION
    # ----------------------------------------------

    config = ZyrnexaConfig(
        vocab_size=vocab_size,
        context_length=CONTEXT_LENGTH
    )

    print("\nModel configuration:")

    print(f"Vocabulary: {config.vocab_size}")
    print(f"Context length: {config.context_length}")
    print(f"Embedding dimension: {config.embedding_dim}")
    print(f"Transformer layers: {config.num_layers}")
    print(f"Attention heads: {config.num_heads}")
    print(f"Feed-forward dimension: {config.feed_forward_dim}")

    # ----------------------------------------------
    # DATASET CREATION
    # ----------------------------------------------

    train_dataset = LanguageModelDataset(
        token_ids=train_ids,
        context_length=CONTEXT_LENGTH
    )

    validation_dataset = LanguageModelDataset(
        token_ids=validation_ids,
        context_length=CONTEXT_LENGTH
    )

    if len(train_dataset) == 0:
        raise ValueError(
            "Training data is too short for the selected context length."
        )

    if len(validation_dataset) == 0:
        raise ValueError(
            "Validation data is too short for the selected context length."
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    print("\nDataset information:")

    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(validation_dataset)}")

    print(f"Training batches: {len(train_loader)}")
    print(f"Validation batches: {len(validation_loader)}")

    # ----------------------------------------------
    # CREATE MODEL
    # ----------------------------------------------

    print("\nInitializing ZYRNEXA V2...")

    model = ZyrnexaModel(config).to(device)

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(f"Model parameters: {parameter_count:,}")

    # ----------------------------------------------
    # OPTIMIZER
    # ----------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    loss_function = nn.CrossEntropyLoss()

    best_validation_loss = float("inf")

    # ----------------------------------------------
    # TRAINING
    # ----------------------------------------------

    print("\nStarting training...")
    print()

    for epoch in range(EPOCHS):

        epoch_start = time.time()

        model.train()

        total_train_loss = 0.0
        total_train_tokens = 0

        for x, y in train_loader:

            x = x.to(device)
            y = y.to(device)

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

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            token_count = y.numel()

            total_train_loss += loss.item() * token_count
            total_train_tokens += token_count

        train_loss = (
            total_train_loss
            / total_train_tokens
        )

        # ------------------------------------------
        # VALIDATION
        # ------------------------------------------

        validation_loss = evaluate(
            model,
            validation_loader,
            loss_function,
            device
        )

        epoch_time = time.time() - epoch_start

        print(
            f"Epoch {epoch + 1:03d}/{EPOCHS} "
            f"| Train: {train_loss:.4f} "
            f"| Validation: {validation_loss:.4f} "
            f"| Time: {epoch_time:.1f}s"
        )

        # ------------------------------------------
        # SAVE LATEST CHECKPOINT
        # ------------------------------------------

        save_checkpoint(
            model,
            optimizer,
            config,
            epoch + 1,
            train_loss,
            validation_loss,
            LATEST_CHECKPOINT
        )

        print("  Latest checkpoint saved.")

        # ------------------------------------------
        # SAVE BEST CHECKPOINT
        # ------------------------------------------

        if validation_loss < best_validation_loss:

            best_validation_loss = validation_loss

            save_checkpoint(
                model,
                optimizer,
                config,
                epoch + 1,
                train_loss,
                validation_loss,
                BEST_CHECKPOINT
            )

            print("  New best validation checkpoint saved.")

        print()

    # ----------------------------------------------
    # COMPLETE
    # ----------------------------------------------

    print("=" * 55)
    print("ZYRNEXA V2 TRAINING COMPLETE")
    print("=" * 55)

    print(f"\nBest validation loss: {best_validation_loss:.4f}")

    print(f"\nLatest checkpoint: {LATEST_CHECKPOINT}")
    print(f"Best checkpoint: {BEST_CHECKPOINT}")


if __name__ == "__main__":
    main()