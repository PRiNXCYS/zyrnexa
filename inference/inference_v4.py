"""
ZYRNEXA V4 - text generation from a trained checkpoint.

The V4 model is a next-token predictor (not yet instruction-tuned), so it
CONTINUES text: give it the start of a sentence or code, not a question.

Usage (from C:\\AI\\ZYRNEXA):
    interactive:  .venv\\Scripts\\python.exe inference\\inference_v4.py
    one prompt:   .venv\\Scripts\\python.exe inference\\inference_v4.py --prompt "def add(a, b):"
    chat (SFT):   .venv\\Scripts\\python.exe inference\\inference_v4.py --chat --checkpoint checkpoints\\v4_sft\\best.pt
    options:      --checkpoint checkpoints\\v4\\latest.pt --tokens 150 --temperature 0.7
                  --top-k 40 --top-p 0.95 --repetition-penalty 1.15 --greedy
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "model" / "v4"))
sys.path.insert(0, str(PROJECT_ROOT / "tokenizer" / "v4"))
from model_v4 import ZyrnexaConfigV4, ZyrnexaModelV4  # noqa: E402
from tokenizer_v4 import TOKENIZER_PATH, ZyrnexaTokenizerV4, file_sha256  # noqa: E402


def load(checkpoint: Path):
    if not checkpoint.exists():
        raise FileNotFoundError(f"{checkpoint} not found (training saves best.pt at the first eval)")
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if ck.get("tokenizer_sha256") != file_sha256(TOKENIZER_PATH):
        raise RuntimeError("checkpoint was trained with a different tokenizer")
    model = ZyrnexaModelV4(ZyrnexaConfigV4(**ck["config"]))
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck.get("step"), ck.get("val", {}).get("mean_loss")


def generate(model, tok, prompt: str, args) -> str:
    ids = torch.tensor([[2] + tok.encode(prompt)])
    out = model.generate(ids, max_new_tokens=args.tokens,
                         temperature=0 if args.greedy else args.temperature,
                         top_k=args.top_k, top_p=args.top_p,
                         repetition_penalty=args.repetition_penalty)
    return tok.decode(out[0, ids.shape[1]:].tolist())


def chat(model, tok, args) -> int:
    """Multi-turn chat for SFT checkpoints, using the exact training format."""
    sys.path.insert(0, str(PROJECT_ROOT / "training" / "v4"))
    from chat_format import build_prompt
    history: list[tuple[str, str]] = []
    print("Chat with ZYRNEXA. Commands: /reset (forget conversation), /exit")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"/exit", "exit", "quit"}:
            break
        if question.lower() == "/reset":
            history.clear()
            print("(conversation cleared)")
            continue
        if not question:
            continue
        ctx = model.config.context_length
        ids = torch.tensor([build_prompt(tok, history, question, ctx - args.tokens)])
        out = model.generate(ids, max_new_tokens=args.tokens,
                             temperature=0 if args.greedy else args.temperature,
                             top_k=args.top_k, top_p=args.top_p,
                             repetition_penalty=args.repetition_penalty)
        reply = tok.decode(out[0, ids.shape[1]:].tolist()).strip()
        print(f"ZYRNEXA: {reply}")
        history.append((question, reply))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="ZYRNEXA V4 generation")
    ap.add_argument("--checkpoint", default=str(PROJECT_ROOT / "checkpoints" / "v4" / "best.pt"))
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--tokens", type=int, default=120)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--repetition-penalty", type=float, default=1.15)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--chat", action="store_true", help="chat mode (use with an SFT checkpoint)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--threads", type=int, default=2, help="keep low if training is running")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    if args.seed is not None:
        torch.manual_seed(args.seed)
    tok = ZyrnexaTokenizerV4.load()
    model, step, val = load(Path(args.checkpoint))
    print(f"ZYRNEXA V4 | {args.checkpoint} | step {step} | val loss {val}")

    if args.chat:
        return chat(model, tok, args)
    if args.prompt is not None:
        print(args.prompt + generate(model, tok, args.prompt, args))
        return 0
    print("Type a prompt to continue (empty line or 'exit' to quit).")
    while True:
        try:
            prompt = input("\n> ")
        except (EOFError, KeyboardInterrupt):
            break
        if prompt.strip().lower() in {"", "exit", "quit"}:
            break
        print(prompt + generate(model, tok, prompt.replace("\\n", "\n"), args))
    return 0


if __name__ == "__main__":
    sys.exit(main())
