
import sys
import inspect
import importlib.util
from pathlib import Path
import torch

# ============================================================
# ZYRNEXA PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = PROJECT_ROOT / "model"
TOKENIZER_DIR = PROJECT_ROOT / "tokenizer"
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "zyrnexa_v2_best.pt"
TOKENIZER_PATH = TOKENIZER_DIR / "tokenizer.py"


# ============================================================
# ADD MODEL DIRECTORY TO PYTHON PATH
# This allows model.py to find config.py, embeddings.py, etc.
# ============================================================

sys.path.insert(0, str(MODEL_DIR))


# ============================================================
# LOAD PYTHON FILE DIRECTLY
# Avoids conflicts with packages named "model" or "tokenizer"
# ============================================================

def load_module(module_name, file_path):

    if not file_path.exists():
        raise FileNotFoundError(
            f"Cannot find required file: {file_path}"
        )

    spec = importlib.util.spec_from_file_location(
        module_name,
        file_path
    )

    if spec is None or spec.loader is None:
        raise ImportError(
            f"Could not load module: {file_path}"
        )

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    return module


# ============================================================
# MAIN DIAGNOSTIC
# ============================================================

def main():

    print("=" * 60)
    print("ZYRNEXA V2 DIAGNOSTIC")
    print("=" * 60)

    # --------------------------------------------------------
    # 1. LOAD TOKENIZER
    # --------------------------------------------------------

    print("\n[1] LOADING TOKENIZER")

    tokenizer_module = load_module(
        "zyrnexa_tokenizer_module",
        TOKENIZER_PATH
    )

    ZyrnexaTokenizer = tokenizer_module.ZyrnexaTokenizer

    print("Tokenizer loaded successfully.")

    print("\nTokenizer methods:")

    for method_name in [
        "__init__",
        "train",
        "encode",
        "decode",
        "save",
        "load"
    ]:

        method = getattr(ZyrnexaTokenizer, method_name, None)

        if method is not None:

            try:
                print(f"  {method_name}: {inspect.signature(method)}")

            except (TypeError, ValueError):
                print(f"  {method_name}: signature unavailable")

    # --------------------------------------------------------
    # 2. LOAD MODEL
    # --------------------------------------------------------

    print("\n[2] LOADING MODEL")

    model_module = load_module(
        "zyrnexa_model_module",
        MODEL_DIR / "model.py"
    )

    ZyrnexaModel = model_module.ZyrnexaModel

    print("Model loaded successfully.")

    print("\nModel methods:")

    for method_name in ["__init__", "forward"]:

        method = getattr(ZyrnexaModel, method_name, None)

        if method is not None:

            try:
                print(f"  {method_name}: {inspect.signature(method)}")

            except (TypeError, ValueError):
                print(f"  {method_name}: signature unavailable")

    # --------------------------------------------------------
    # 3. LOAD CHECKPOINT
    # --------------------------------------------------------

    print("\n[3] LOADING V2 BEST CHECKPOINT")

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False
    )

    print("Checkpoint loaded successfully.")

    print("\nCheckpoint information:")

    print("Keys:", list(checkpoint.keys()))
    print("Epoch:", checkpoint.get("epoch"))
    print("Training loss:", checkpoint.get("train_loss"))
    print("Validation loss:", checkpoint.get("validation_loss"))
    print("Tokenizer:", checkpoint.get("tokenizer"))

    # --------------------------------------------------------
    # 4. MODEL CONFIGURATION
    # --------------------------------------------------------

    print("\n[4] SAVED MODEL CONFIGURATION")

    config = checkpoint.get("config", {})

    if config:

        for key, value in config.items():
            print(f"  {key}: {value}")

    else:
        print("No configuration found in checkpoint.")

    # --------------------------------------------------------
    # 5. MODEL WEIGHTS
    # --------------------------------------------------------

    print("\n[5] MODEL WEIGHTS")

    state = checkpoint.get("model_state_dict", {})

    print("Number of weight tensors:", len(state))

    print("\nFirst 15 weight names:")

    for name in list(state.keys())[:15]:
        print("  -", name)

    # --------------------------------------------------------
    # 6. SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("DIAGNOSTIC COMPLETE")
    print("=" * 60)

    print("\nProject root:", PROJECT_ROOT)
    print("Tokenizer file:", TOKENIZER_PATH)
    print("Checkpoint:", CHECKPOINT_PATH)

    print("\nZYRNEXA V2 files were inspected.")
    print("No model weights or training files were modified.")


if __name__ == "__main__":
    try:
        main()

    except Exception as error:

        print("\n" + "=" * 60)
        print("DIAGNOSTIC FAILED")
        print("=" * 60)

        print(type(error).__name__ + ":", error)

        raise
