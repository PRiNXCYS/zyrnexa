
import argparse
import hashlib
import sys
from pathlib import Path

import torch


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(r"C:\AI\ZYRNEXA")

TOKENIZER_DIR = PROJECT_ROOT / "tokenizer"
MODEL_DIR = PROJECT_ROOT / "model"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / "v3"


# ============================================================
# IMPORT ZYRNEXA COMPONENTS
# ============================================================

for directory in (TOKENIZER_DIR, MODEL_DIR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from tokenizer_v3 import ZyrnexaTokenizerV3
from config_v3 import ZyrnexaConfigV3
from model_v3 import ZyrnexaModelV3


# ============================================================
# UTILITIES
# ============================================================

def sha256_file(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def load_checkpoint(path, device):
    try:
        return torch.load(
            path,
            map_location=device,
            weights_only=False
        )
    except TypeError:
        return torch.load(path, map_location=device)


# ============================================================
# LOAD TRAINED ZYRNEXA
# ============================================================

def load_zyrnexa(checkpoint_name):
    device = torch.device("cpu")

    tokenizer_path = (
        TOKENIZER_DIR / "tokenizer_v3.json"
    )

    if checkpoint_name == "best":
        checkpoint_path = CHECKPOINT_DIR / "best.pt"
    else:
        checkpoint_path = CHECKPOINT_DIR / "latest.pt"

    if not tokenizer_path.exists():
        raise FileNotFoundError(
            f"Tokenizer not found: {tokenizer_path}"
        )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    print("Loading ZYRNEXA V3...")

    tokenizer = ZyrnexaTokenizerV3.load(
        tokenizer_path
    )

    checkpoint = load_checkpoint(
        checkpoint_path,
        device
    )

    if checkpoint.get("version") != "ZYRNEXA_V3":
        raise ValueError(
            "The selected checkpoint is not a ZYRNEXA V3 checkpoint."
        )

    current_tokenizer_hash = sha256_file(tokenizer_path)

    if checkpoint.get("tokenizer_sha256") != current_tokenizer_hash:
        raise ValueError(
            "Tokenizer does not match the selected checkpoint. "
            "Restore the tokenizer used during training."
        )

    config_data = checkpoint.get("config")

    if not config_data:
        raise ValueError(
            "Checkpoint does not contain model configuration."
        )

    config = ZyrnexaConfigV3(**config_data)

    if config.vocab_size != len(tokenizer.vocab):
        raise ValueError(
            "Model vocabulary and tokenizer vocabulary do not match."
        )

    model = ZyrnexaModelV3(config)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(device)
    model.eval()

    print()
    print("ZYRNEXA V3 LOADED SUCCESSFULLY")
    print("-" * 55)
    print(f"Checkpoint: {checkpoint_path.name}")
    print(f"Vocabulary: {len(tokenizer.vocab):,}")
    print(f"Parameters: {model.count_parameters():,}")
    print(f"Context length: {config.context_length}")
    print(f"Training epoch: {checkpoint['epoch']}")
    print(f"Global training steps: {checkpoint['global_step']}")
    print(f"Best validation loss: {checkpoint['best_val_loss']:.6f}")
    print(f"Device: {device}")
    print("-" * 55)

    return model, tokenizer, config, device


# ============================================================
# TOP-K SAMPLING
# ============================================================

def sample_next_token(logits, temperature=0.8, top_k=40):
    logits = logits.float()

    # Never generate padding, unknown, or a new BOS token.
    logits[0] = float("-inf")
    logits[1] = float("-inf")
    logits[2] = float("-inf")

    # Temperature <= 0 uses greedy decoding.
    if temperature <= 0:
        return torch.argmax(logits, dim=-1).item()

    logits = logits / temperature

    if top_k > 0:
        k = min(top_k, logits.numel())

        values, _ = torch.topk(logits, k)

        threshold = values[-1]

        logits[logits < threshold] = float("-inf")

    probabilities = torch.softmax(logits, dim=-1)

    if not torch.isfinite(probabilities).all():
        raise RuntimeError(
            "Invalid token probabilities encountered."
        )

    return torch.multinomial(
        probabilities,
        num_samples=1
    ).item()


# ============================================================
# TEXT GENERATION
# ============================================================

@torch.no_grad()
def generate(
    model,
    tokenizer,
    config,
    prompt,
    max_new_tokens=100,
    temperature=0.8,
    top_k=40,
    device=None
):
    if max_new_tokens < 1:
        raise ValueError(
            "max_new_tokens must be at least 1."
        )

    if top_k < 0:
        raise ValueError(
            "top_k cannot be negative."
        )

    if device is None:
        device = torch.device("cpu")

    prompt_ids = tokenizer.encode(
        prompt,
        add_bos=True,
        add_eos=False
    )

    if not prompt_ids:
        prompt_ids = [tokenizer.BOS_ID]

    generated_ids = []

    for _ in range(max_new_tokens):

        # Keep only the most recent context tokens.
        context_ids = prompt_ids[-config.context_length:]

        input_tensor = torch.tensor(
            [context_ids],
            dtype=torch.long,
            device=device
        )

        logits = model(input_tensor)

        # Only the final position predicts the next token.
        next_token_logits = logits[0, -1, :]

        next_token = sample_next_token(
            next_token_logits,
            temperature=temperature,
            top_k=top_k
        )

        if next_token == tokenizer.EOS_ID:
            break

        prompt_ids.append(next_token)
        generated_ids.append(next_token)

    return tokenizer.decode(generated_ids)


# ============================================================
# INTERACTIVE CHAT
# ============================================================

def interactive_mode(
    model,
    tokenizer,
    config,
    device,
    temperature,
    top_k,
    max_new_tokens
):
    print()
    print("=" * 55)
    print("ZYRNEXA V3 INTERACTIVE MODE")
    print("=" * 55)
    print("Enter a prompt to generate text.")
    print("Commands: /exit or /quit")
    print("=" * 55)

    while True:
        try:
            prompt = input("\nYou: ").strip()

        except (KeyboardInterrupt, EOFError):
            print("\nExiting ZYRNEXA.")
            break

        if not prompt:
            continue

        if prompt.lower() in ("/exit", "/quit"):
            print("ZYRNEXA session ended.")
            break

        try:
            response = generate(
                model=model,
                tokenizer=tokenizer,
                config=config,
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                device=device
            )

            print()
            print("ZYRNEXA:")
            print(response if response else "[No text generated]")

        except Exception as exc:
            print(f"Generation error: {exc}")


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="ZYRNEXA V3 text generation"
    )

    parser.add_argument(
        "--checkpoint",
        choices=["best", "latest"],
        default="best"
    )

    parser.add_argument(
        "--prompt",
        type=str,
        default=None
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=100
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=40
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

    args = parser.parse_args()

    if args.max_new_tokens < 1:
        raise ValueError(
            "Maximum new tokens must be at least 1."
        )

    if args.top_k < 0:
        raise ValueError(
            "Top-k cannot be negative."
        )

    if args.threads < 1:
        raise ValueError(
            "Thread count must be at least 1."
        )

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)

    model, tokenizer, config, device = load_zyrnexa(
        args.checkpoint
    )

    if args.prompt is not None:
        print()
        print("Prompt:")
        print(args.prompt)

        response = generate(
            model=model,
            tokenizer=tokenizer,
            config=config,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            device=device
        )

        print()
        print("ZYRNEXA:")
        print(response if response else "[No text generated]")

    else:
        interactive_mode(
            model=model,
            tokenizer=tokenizer,
            config=config,
            device=device,
            temperature=args.temperature,
            top_k=args.top_k,
            max_new_tokens=args.max_new_tokens
        )


if __name__ == "__main__":
    main()
