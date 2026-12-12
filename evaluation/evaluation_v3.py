
import sys
import json
import torch
import hashlib
import argparse
from pathlib import Path
from collections import Counter

ROOT = Path(r"C:\AI\ZYRNEXA")
MODEL_DIR = ROOT / "model"
TOKENIZER_DIR = ROOT / "tokenizer"
CHECKPOINT_DIR = ROOT / "checkpoints" / "v3"
RESULTS_DIR = ROOT / "evaluation"

sys.path.insert(0, str(MODEL_DIR))
sys.path.insert(0, str(TOKENIZER_DIR))

from config_v3 import ZyrnexaConfigV3
from model_v3 import ZyrnexaModelV3
from tokenizer_v3 import ZyrnexaTokenizerV3

DEVICE = torch.device("cpu")

TESTS = [
    {
        "category": "General language",
        "prompt": "Artificial intelligence is",
    },
    {
        "category": "Python",
        "prompt": "def calculate_total(price, tax):",
    },
    {
        "category": "SQL",
        "prompt": "SELECT * FROM clients WHERE",
    },
    {
        "category": "Networking",
        "prompt": "A computer network is",
    },
    {
        "category": "Cybersecurity",
        "prompt": "The purpose of authentication is",
    },
    {
        "category": "Reasoning",
        "prompt": "If all servers need electricity, and this machine is a server, then",
    },
]


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def load_checkpoint_value(checkpoint, possible_keys):
    for key in possible_keys:
        if key in checkpoint:
            return checkpoint[key]

    raise KeyError(
        f"Could not find checkpoint field. Tried: {possible_keys}"
    )


def load_system():
    print("Loading ZYRNEXA V3 evaluation system...")

    tokenizer_path = TOKENIZER_DIR / "tokenizer_v3.json"
    checkpoint_path = CHECKPOINT_DIR / "best.pt"

    if not tokenizer_path.exists():
        raise FileNotFoundError(tokenizer_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    tokenizer = ZyrnexaTokenizerV3.load(tokenizer_path)

    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location=DEVICE,
            weights_only=False,
        )
    except TypeError:
        checkpoint = torch.load(
            checkpoint_path,
            map_location=DEVICE,
        )

    config_data = checkpoint["config"]

    if isinstance(config_data, dict):
        config = ZyrnexaConfigV3(**config_data)
    else:
        config = config_data

    model = ZyrnexaModelV3(config).to(DEVICE)

    model_state = load_checkpoint_value(
        checkpoint,
        ["model_state_dict", "model_state", "model"],
    )

    model.load_state_dict(model_state)
    model.eval()

    saved_hash = checkpoint.get("tokenizer_sha256")

    if saved_hash:
        actual_hash = sha256_file(tokenizer_path)

        if actual_hash != saved_hash:
            raise ValueError(
                "Tokenizer hash does not match checkpoint!"
            )

    print("Model loaded successfully.")
    print("Parameters:", model.count_parameters())

    return model, tokenizer, config


def generate(model, tokenizer, prompt, max_tokens=100):
    token_ids = tokenizer.encode(prompt, add_bos=True)

    generated = []

    with torch.no_grad():
        for _ in range(max_tokens):
            context = token_ids[-model.config.context_length:]

            input_tensor = torch.tensor(
                [context],
                dtype=torch.long,
                device=DEVICE,
            )

            logits = model(input_tensor)
            next_logits = logits[0, -1, :].clone()

            next_logits[0] = float("-inf")  # PAD
            next_logits[1] = float("-inf")  # UNK
            next_logits[2] = float("-inf")  # BOS

            next_token = torch.argmax(next_logits).item()

            if next_token == 3:  # EOS
                break

            generated.append(next_token)
            token_ids.append(next_token)

    return tokenizer.decode(generated), generated


def calculate_metrics(token_ids):
    if not token_ids:
        return {
            "generated_tokens": 0,
            "unique_token_ratio": 0,
            "repeated_bigram_ratio": 0,
        }

    unique_ratio = len(set(token_ids)) / len(token_ids)

    bigrams = [
        tuple(token_ids[i:i + 2])
        for i in range(len(token_ids) - 1)
    ]

    if bigrams:
        counts = Counter(bigrams)
        repeated = sum(count - 1 for count in counts.values())
        repeated_ratio = repeated / len(bigrams)
    else:
        repeated_ratio = 0

    return {
        "generated_tokens": len(token_ids),
        "unique_token_ratio": round(unique_ratio, 4),
        "repeated_bigram_ratio": round(repeated_ratio, 4),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--max-tokens", type=int, default=100)

    args = parser.parse_args()

    if args.max_tokens < 1:
        raise ValueError("--max-tokens must be at least 1.")

    torch.set_num_threads(4)

    model, tokenizer, config = load_system()

    results = []

    print("\n" + "=" * 60)
    print("ZYRNEXA V3 AUTOMATED EVALUATION")
    print("=" * 60)

    for index, test in enumerate(TESTS, start=1):
        print(f"\nTEST {index}/{len(TESTS)}: {test['category']}")
        print("-" * 60)

        output, token_ids = generate(
            model,
            tokenizer,
            test["prompt"],
            args.max_tokens,
        )

        metrics = calculate_metrics(token_ids)

        print("PROMPT:")
        print(test["prompt"])

        print("\nZYRNEXA:")
        print(output if output.strip() else "[No output]")

        print("\nMETRICS:")
        for key, value in metrics.items():
            print(f"{key}: {value}")

        results.append({
            "category": test["category"],
            "prompt": test["prompt"],
            "output": output,
            "metrics": metrics,
        })

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output_path = RESULTS_DIR / "v3_results.json"

    report = {
        "model": "ZYRNEXA V3",
        "checkpoint": "best.pt",
        "parameters": model.count_parameters(),
        "vocabulary": tokenizer.vocab_size,
        "context_length": config.context_length,
        "results": results,
    }

    output_path.write_text(
        json.dumps(report, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("EVALUATION COMPLETED")
    print("=" * 60)
    print("Tests completed:", len(results))
    print("Results saved to:", output_path)


if __name__ == "__main__":
    main()
