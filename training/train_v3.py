
import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn as nn


# ------------------------------------------------------------
# PROJECT PATHS
# ------------------------------------------------------------

PROJECT_ROOT = Path(r"C:\AI\ZYRNEXA")

TOKENIZER_DIR = PROJECT_ROOT / "tokenizer"
MODEL_DIR = PROJECT_ROOT / "model"
TRAINING_DIR = PROJECT_ROOT / "training"
DATA_DIR = PROJECT_ROOT / "data" / "v3"

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / "v3"

LATEST_CHECKPOINT = CHECKPOINT_DIR / "latest.pt"
BEST_CHECKPOINT = CHECKPOINT_DIR / "best.pt"
HISTORY_FILE = CHECKPOINT_DIR / "history.json"


# ------------------------------------------------------------
# IMPORT PROJECT COMPONENTS
# ------------------------------------------------------------

for directory in (TOKENIZER_DIR, MODEL_DIR, TRAINING_DIR):
    directory_string = str(directory)

    if directory_string not in sys.path:
        sys.path.insert(0, directory_string)

from tokenizer_v3 import ZyrnexaTokenizerV3
from config_v3 import ZyrnexaConfigV3
from model_v3 import ZyrnexaModelV3

from dataset_v3 import (
    load_documents,
    tokenize_documents,
    LanguageModelDatasetV3,
)


# ------------------------------------------------------------
# REPRODUCIBILITY
# ------------------------------------------------------------

def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ------------------------------------------------------------
# FILE UTILITIES
# ------------------------------------------------------------

def sha256_file(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_suffix(path.suffix + ".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)

    os.replace(temporary_path, path)


def atomic_torch_save(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_suffix(path.suffix + ".tmp")

    torch.save(data, temporary_path)
    os.replace(temporary_path, path)


# ------------------------------------------------------------
# CHECKPOINT UTILITIES
# ------------------------------------------------------------

def load_checkpoint(path, device):
    try:
        return torch.load(
            path,
            map_location=device,
            weights_only=False
        )
    except TypeError:
        # Compatibility with PyTorch versions without weights_only.
        return torch.load(path, map_location=device)


def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    config,
    tokenizer_hash,
    epoch,
    next_batch,
    best_val_loss,
    no_improvement,
    global_step,
    history,
    seed
):
    checkpoint = {
        "version": "ZYRNEXA_V3",
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),

        "config": asdict(config),
        "tokenizer_sha256": tokenizer_hash,

        "epoch": epoch,
        "next_batch": next_batch,

        "best_val_loss": best_val_loss,
        "no_improvement": no_improvement,
        "global_step": global_step,

        "history": history,
        "seed": seed,

        "torch_rng_state": torch.get_rng_state(),
        "python_rng_state": random.getstate(),
    }

    atomic_torch_save(checkpoint, path)


# ------------------------------------------------------------
# DATASET PREPARATION
# ------------------------------------------------------------

def prepare_dataset(directory, tokenizer, config, name):
    print()
    print(f"Loading {name} documents...")

    documents = load_documents(directory)

    if not documents:
        raise ValueError(
            f"No documents found in {directory}"
        )

    print(f"Documents: {len(documents)}")

    token_ids = tokenize_documents(documents, tokenizer)

    print(f"Tokens: {len(token_ids):,}")

    dataset = LanguageModelDatasetV3(
        token_ids=token_ids,
        context_length=config.context_length,
        stride=config.context_length // 2
    )

    print(f"Training samples: {len(dataset):,}")

    return dataset


# ------------------------------------------------------------
# BATCH PROCESSING
# ------------------------------------------------------------

def make_batch(dataset, indices, device):
    inputs = []
    targets = []

    for index in indices:
        x, y = dataset[index]
        inputs.append(x)
        targets.append(y)

    input_batch = torch.stack(inputs).to(device)
    target_batch = torch.stack(targets).to(device)

    return input_batch, target_batch


def calculate_loss(logits, targets, loss_function):
    return loss_function(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1)
    )


# ------------------------------------------------------------
# VALIDATION
# ------------------------------------------------------------

def evaluate(model, dataset, batch_size, device, loss_function):
    model.eval()

    total_loss = 0.0
    total_tokens = 0

    indices = list(range(len(dataset)))

    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start:start + batch_size]

            inputs, targets = make_batch(
                dataset,
                batch_indices,
                device
            )

            logits = model(inputs)

            loss = calculate_loss(
                logits,
                targets,
                loss_function
            )

            token_count = targets.numel()

            total_loss += loss.item() * token_count
            total_tokens += token_count

    if total_tokens == 0:
        raise RuntimeError("Validation dataset produced no tokens.")

    return total_loss / total_tokens


# ------------------------------------------------------------
# TRAINING
# ------------------------------------------------------------

def train_batch(
    model,
    optimizer,
    dataset,
    indices,
    device,
    loss_function
):
    model.train()

    inputs, targets = make_batch(
        dataset,
        indices,
        device
    )

    optimizer.zero_grad(set_to_none=True)

    logits = model(inputs)

    loss = calculate_loss(
        logits,
        targets,
        loss_function
    )

    if not torch.isfinite(loss):
        raise RuntimeError(
            f"Non-finite training loss detected: {loss.item()}"
        )

    loss.backward()

    gradient_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0
    )

    if not torch.isfinite(gradient_norm):
        raise RuntimeError("Non-finite gradient norm detected.")

    optimizer.step()

    return loss.item(), targets.numel()


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="ZYRNEXA V3 training engine"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=5
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=2
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=3e-4
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=4
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--max-batches",
        type=int,
        default=0,
        help="Maximum training batches for this run. 0 means unlimited."
    )

    parser.add_argument(
        "--resume",
        action="store_true"
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=3
    )

    args = parser.parse_args()

    if args.epochs < 1:
        raise ValueError("Epoch count must be at least 1.")

    if args.batch_size < 1:
        raise ValueError("Batch size must be at least 1.")

    if args.learning_rate <= 0:
        raise ValueError("Learning rate must be positive.")

    if args.threads < 1:
        raise ValueError("Thread count must be at least 1.")

    if args.max_batches < 0:
        raise ValueError("Maximum batches cannot be negative.")

    if args.patience < 1:
        raise ValueError("Patience must be at least 1.")

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(args.threads)

    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    set_seed(args.seed)

    device = torch.device("cpu")

    print("=" * 65)
    print("ZYRNEXA V3 TRAINING ENGINE")
    print("=" * 65)

    print(f"Device: {device}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CPU threads: {torch.get_num_threads()}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"Maximum epochs: {args.epochs}")

    # --------------------------------------------------------
    # LOAD TOKENIZER
    # --------------------------------------------------------

    tokenizer_path = TOKENIZER_DIR / "tokenizer_v3.json"

    if not tokenizer_path.exists():
        raise FileNotFoundError(
            f"Tokenizer not found: {tokenizer_path}"
        )

    print()
    print("[1] Loading tokenizer...")

    tokenizer = ZyrnexaTokenizerV3.load(tokenizer_path)

    tokenizer_hash = sha256_file(tokenizer_path)

    print(f"Vocabulary: {len(tokenizer.vocab)}")
    print(f"Tokenizer SHA-256: {tokenizer_hash[:16]}...")

    # --------------------------------------------------------
    # MODEL CONFIGURATION
    # --------------------------------------------------------

    print()
    print("[2] Creating model configuration...")

    config = ZyrnexaConfigV3(
        vocab_size=len(tokenizer.vocab),
        context_length=256,
        embedding_dim=128,
        num_layers=4,
        num_heads=4,
        feed_forward_dim=512,
        dropout=0.0
    )

    # --------------------------------------------------------
    # LOAD DATASETS
    # --------------------------------------------------------

    print()
    print("[3] Preparing datasets...")

    train_dataset = prepare_dataset(
        DATA_DIR / "train",
        tokenizer,
        config,
        "TRAINING"
    )

    validation_dataset = prepare_dataset(
        DATA_DIR / "validation",
        tokenizer,
        config,
        "VALIDATION"
    )

    # --------------------------------------------------------
    # INITIALIZE MODEL
    # --------------------------------------------------------

    print()
    print("[4] Initializing model...")

    model = ZyrnexaModelV3(config).to(device)

    parameter_count = model.count_parameters()

    print(f"Parameters: {parameter_count:,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=0.01
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=1
    )

    loss_function = nn.CrossEntropyLoss()

    # --------------------------------------------------------
    # TRAINING STATE
    # --------------------------------------------------------

    start_epoch = 0
    next_batch = 0
    global_step = 0

    best_val_loss = float("inf")
    no_improvement = 0
    history = []

    # --------------------------------------------------------
    # RESUME
    # --------------------------------------------------------

    if args.resume:
        if not LATEST_CHECKPOINT.exists():
            raise FileNotFoundError(
                "Cannot resume: latest checkpoint does not exist."
            )

        print()
        print("[5] Restoring checkpoint...")

        checkpoint = load_checkpoint(
            LATEST_CHECKPOINT,
            device
        )

        if checkpoint.get("version") != "ZYRNEXA_V3":
            raise ValueError("Checkpoint is not a ZYRNEXA V3 checkpoint.")

        if checkpoint.get("config") != asdict(config):
            raise ValueError(
                "Model configuration differs from checkpoint."
            )

        if checkpoint.get("tokenizer_sha256") != tokenizer_hash:
            raise ValueError(
                "Tokenizer has changed since this checkpoint was saved."
            )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        scheduler.load_state_dict(
            checkpoint["scheduler_state_dict"]
        )

        start_epoch = checkpoint["epoch"]
        next_batch = checkpoint["next_batch"]

        best_val_loss = checkpoint["best_val_loss"]
        no_improvement = checkpoint["no_improvement"]
        global_step = checkpoint["global_step"]

        history = checkpoint.get("history", [])

        if "torch_rng_state" in checkpoint:
            torch.set_rng_state(checkpoint["torch_rng_state"])

        if "python_rng_state" in checkpoint:
            random.setstate(checkpoint["python_rng_state"])

        print(f"Resumed epoch: {start_epoch + 1}")
        print(f"Next batch: {next_batch}")
        print(f"Global step: {global_step}")

    else:
        if LATEST_CHECKPOINT.exists():
            raise FileExistsError(
                "A V3 checkpoint already exists. "
                "Use --resume to continue training, "
                "or back up the checkpoint before starting over."
            )

        print()
        print("[5] Starting new training run...")

    # --------------------------------------------------------
    # TRAINING LOOP
    # --------------------------------------------------------

    print()
    print("=" * 65)
    print("TRAINING STARTED")
    print("=" * 65)

    batches_per_epoch = math.ceil(
        len(train_dataset) / args.batch_size
    )

    batches_this_run = 0
    training_finished = True

    for epoch in range(start_epoch, args.epochs):

        # A deterministic permutation allows exact batch-position
        # recovery when resuming a saved checkpoint.
        generator = torch.Generator()
        generator.manual_seed(args.seed + epoch)

        permutation = torch.randperm(
            len(train_dataset),
            generator=generator
        ).tolist()

        batch_start = next_batch if epoch == start_epoch else 0

        if batch_start > batches_per_epoch:
            raise ValueError("Checkpoint batch position is invalid.")

        epoch_loss_total = 0.0
        epoch_token_total = 0

        epoch_started = time.time()

        print()
        print(f"Epoch {epoch + 1}/{args.epochs}")

        for batch_number in range(batch_start, batches_per_epoch):

            start = batch_number * args.batch_size
            end = min(
                start + args.batch_size,
                len(permutation)
            )

            indices = permutation[start:end]

            loss, token_count = train_batch(
                model,
                optimizer,
                train_dataset,
                indices,
                device,
                loss_function
            )

            epoch_loss_total += loss * token_count
            epoch_token_total += token_count

            global_step += 1
            batches_this_run += 1

            # The next batch is saved, so a resume will not
            # repeat an optimizer update.
            next_batch = batch_number + 1

            if global_step % 10 == 0:
                print(
                    f"Step {global_step:6d} | "
                    f"Batch {batch_number + 1}/{batches_per_epoch} | "
                    f"Loss {loss:.4f}"
                )

            # Save progress periodically.
            if global_step % 10 == 0:
                save_checkpoint(
                    LATEST_CHECKPOINT,
                    model,
                    optimizer,
                    scheduler,
                    config,
                    tokenizer_hash,
                    epoch,
                    next_batch,
                    best_val_loss,
                    no_improvement,
                    global_step,
                    history,
                    args.seed
                )

            # Optional limit for a short training run.
            if (
                args.max_batches > 0
                and batches_this_run >= args.max_batches
            ):
                training_finished = False
                break

        if not training_finished:
            print()
            print("Batch limit reached.")
            print("Saving current training progress...")

            save_checkpoint(
                LATEST_CHECKPOINT,
                model,
                optimizer,
                scheduler,
                config,
                tokenizer_hash,
                epoch,
                next_batch,
                best_val_loss,
                no_improvement,
                global_step,
                history,
                args.seed
            )

            break

        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

        train_loss = (
            epoch_loss_total / epoch_token_total
            if epoch_token_total else float("inf")
        )

        val_loss = evaluate(
            model,
            validation_dataset,
            args.batch_size,
            device,
            loss_function
        )

        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        elapsed = time.time() - epoch_started

        improved = val_loss < best_val_loss

        if improved:
            best_val_loss = val_loss
            no_improvement = 0
        else:
            no_improvement += 1

        record = {
            "epoch": epoch + 1,
            "global_step": global_step,
            "training_loss": train_loss,
            "validation_loss": val_loss,
            "learning_rate": current_lr,
            "elapsed_seconds": elapsed
        }

        history.append(record)

        save_json(HISTORY_FILE, history)

        # The epoch is complete. A resume starts at the next epoch.
        next_epoch = epoch + 1

        print()
        print("-" * 65)
        print(f"Epoch: {epoch + 1}")
        print(f"Training loss: {train_loss:.6f}")
        print(f"Validation loss: {val_loss:.6f}")
        print(f"Best validation loss: {best_val_loss:.6f}")
        print(f"Learning rate: {current_lr:.8f}")
        print(f"Time: {elapsed:.2f} seconds")
        print("-" * 65)

        if improved:
            save_checkpoint(
                BEST_CHECKPOINT,
                model,
                optimizer,
                scheduler,
                config,
                tokenizer_hash,
                next_epoch,
                0,
                best_val_loss,
                no_improvement,
                global_step,
                history,
                args.seed
            )

            print("New best checkpoint saved.")

        save_checkpoint(
            LATEST_CHECKPOINT,
            model,
            optimizer,
            scheduler,
            config,
            tokenizer_hash,
            next_epoch,
            0,
            best_val_loss,
            no_improvement,
            global_step,
            history,
            args.seed
        )

        print("Latest checkpoint saved.")

        if no_improvement >= args.patience:
            print()
            print("Early stopping: validation loss did not improve.")
            break

    # --------------------------------------------------------
    # FINISH
    # --------------------------------------------------------

    print()
    print("=" * 65)

    if training_finished:
        print("ZYRNEXA V3 TRAINING FINISHED")
    else:
        print("ZYRNEXA V3 TRAINING PAUSED SAFELY")

    print("=" * 65)

    print(f"Global steps: {global_step}")
    print(f"Best validation loss: {best_val_loss:.6f}")

    print()
    print(f"Latest checkpoint: {LATEST_CHECKPOINT}")
    print(f"Best checkpoint:   {BEST_CHECKPOINT}")
    print(f"Training history:  {HISTORY_FILE}")


if __name__ == "__main__":
    main()
