import os
import sys

import torch


PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_DIR = os.path.join(PROJECT_ROOT, "model")
TOKENIZER_DIR = os.path.join(PROJECT_ROOT, "tokenizer")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")

sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, TOKENIZER_DIR)

from config import ZyrnexaConfig
from model import ZyrnexaModel
from tokenizer import ZyrnexaTokenizer


TOKENIZER_PATH = os.path.join(
    TOKENIZER_DIR,
    "tokenizer.json"
)

CHECKPOINT_PATH = os.path.join(
    CHECKPOINT_DIR,
    "zyrnexa_bpe_best.pt"
)

PROMPT = "Zyrnexa is"

MAX_NEW_TOKENS = 80


def generate(model, tokenizer, prompt):

    token_ids = tokenizer.encode(prompt)

    input_ids = torch.tensor(
        [token_ids],
        dtype=torch.long
    )

    model.eval()

    with torch.no_grad():

        for _ in range(MAX_NEW_TOKENS):

            input_context = input_ids[
                :, -model.config.context_length:
            ]

            logits = model(input_context)

            next_token_logits = logits[:, -1, :]

            # Prevent generation of special tokens
            next_token_logits[:, :4] = float("-inf")

            next_token = torch.argmax(
                next_token_logits,
                dim=-1,
                keepdim=True
            )

            input_ids = torch.cat(
                [input_ids, next_token],
                dim=1
            )

    return tokenizer.decode(
        input_ids[0].tolist()
    )


def main():

    print("=" * 50)
    print("ZYRNEXA TEXT GENERATION")
    print("=" * 50)

    print("\nLoading tokenizer...")

    tokenizer = ZyrnexaTokenizer.load(
        TOKENIZER_PATH
    )

    config = ZyrnexaConfig(
        vocab_size=tokenizer.get_vocab_size(),
        context_length=64
    )

    print("Loading model...")

    model = ZyrnexaModel(config)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu"
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    print("Model loaded successfully.")

    print(
        f"Checkpoint epoch: {checkpoint['epoch']}"
    )

    print(
        f"Training loss: {checkpoint['loss']:.4f}"
    )

    print("\nGenerating text...")

    output = generate(
        model,
        tokenizer,
        PROMPT
    )

    print("\n" + "=" * 50)
    print("GENERATION RESULT")
    print("=" * 50)

    print("\nPrompt:")
    print(PROMPT)

    print("\nGenerated text:")
    print(output)

    print("\n" + "=" * 50)


if __name__ == "__main__":
    main()