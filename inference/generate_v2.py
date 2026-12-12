
import os
import sys
import torch

# ============================================================
# ZYRNEXA V2 - TEXT GENERATION
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_DIR = os.path.join(PROJECT_ROOT, "model")
TOKENIZER_DIR = os.path.join(PROJECT_ROOT, "tokenizer")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")

# Allow Python to find the existing model modules
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, TOKENIZER_DIR)

from config import ZyrnexaConfig
from model import ZyrnexaModel
from tokenizer import ZyrnexaTokenizer


# ============================================================
# FILE PATHS
# ============================================================

TOKENIZER_PATH = os.path.join(
    TOKENIZER_DIR,
    "tokenizer_v2.json"
)

CHECKPOINT_PATH = os.path.join(
    CHECKPOINT_DIR,
    "zyrnexa_v2_best.pt"
)


# ============================================================
# GENERATION SETTINGS
# ============================================================

MAX_NEW_TOKENS = 80


# ============================================================
# TEXT GENERATION FUNCTION
# ============================================================

def generate(model, tokenizer, prompt, max_new_tokens=80):

    token_ids = tokenizer.encode(prompt)

    if not token_ids:
        raise ValueError("The prompt produced no tokens.")

    input_ids = torch.tensor(
        [token_ids],
        dtype=torch.long
    )

    model.eval()

    with torch.no_grad():

        for _ in range(max_new_tokens):

            # Keep only the most recent context tokens
            input_context = input_ids[
                :, -model.config.context_length:
            ]

            # Get model predictions
            logits = model(input_context)

            # Select predictions for the next token
            next_token_logits = logits[:, -1, :].clone()

            # Prevent generation of special tokens
            next_token_logits[:, :4] = float("-inf")

            # Choose the most likely next token
            next_token = torch.argmax(
                next_token_logits,
                dim=-1,
                keepdim=True
            )

            # Append the predicted token
            input_ids = torch.cat(
                [input_ids, next_token],
                dim=1
            )

    # Convert token IDs back into readable text
    return tokenizer.decode(
        input_ids[0].tolist()
    )


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    print("=" * 60)
    print("              ZYRNEXA V2 TEXT GENERATION")
    print("=" * 60)

    # --------------------------------------------------------
    # CHECK FILES
    # --------------------------------------------------------

    print("\nChecking required files...")

    if not os.path.exists(TOKENIZER_PATH):
        raise FileNotFoundError(
            f"Tokenizer not found: {TOKENIZER_PATH}"
        )

    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    print("Tokenizer file found.")
    print("Checkpoint file found.")

    # --------------------------------------------------------
    # LOAD CHECKPOINT
    # --------------------------------------------------------

    print("\nLoading V2 checkpoint...")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False
    )

    # --------------------------------------------------------
    # LOAD TOKENIZER
    # --------------------------------------------------------

    print("\nLoading V2 tokenizer...")

    tokenizer = ZyrnexaTokenizer.load(
        TOKENIZER_PATH
    )

    print("Tokenizer loaded successfully.")

    # --------------------------------------------------------
    # LOAD MODEL CONFIGURATION
    # --------------------------------------------------------

    print("\nLoading model configuration...")

    config = ZyrnexaConfig(
        **checkpoint["config"]
    )

    print("Vocabulary size:", config.vocab_size)
    print("Context length:", config.context_length)
    print("Embedding dimension:", config.embedding_dim)
    print("Transformer layers:", config.num_layers)
    print("Attention heads:", config.num_heads)

    # --------------------------------------------------------
    # INITIALIZE MODEL
    # --------------------------------------------------------

    print("\nInitializing ZYRNEXA V2...")

    model = ZyrnexaModel(config)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("Model weights loaded successfully.")

    print("\nCheckpoint information:")
    print("Epoch:", checkpoint["epoch"])
    print("Training loss:", checkpoint["train_loss"])
    print("Validation loss:", checkpoint["validation_loss"])

    # --------------------------------------------------------
    # INTERACTIVE GENERATION
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("ZYRNEXA IS READY")
    print("=" * 60)

    print("\nEnter a prompt for ZYRNEXA.")
    print("Type 'exit' to quit.")

    while True:

        print("\n" + "-" * 60)

        prompt = input("You: ").strip()

        if prompt.lower() in ["exit", "quit"]:
            print("\nShutting down ZYRNEXA V2.")
            break

        if not prompt:
            print("Please enter some text.")
            continue

        print("\nZYRNEXA is generating...")

        try:

            output = generate(
                model,
                tokenizer,
                prompt,
                MAX_NEW_TOKENS
            )

            print("\nZYRNEXA:")
            print(output)

        except Exception as error:

            print("\nGeneration error:")
            print(type(error).__name__, error)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
