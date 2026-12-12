"""
Talk to ZYRNEXA V7 chat (after finetune_sft_v7.py).

Usage (from the repo root):
    python training/v7/chat_v7.py --ckpt checkpoints/v7_chat/best.pt
    python training/v7/chat_v7.py --ckpt ... --ask "What is XSS?"     (one question, then exit)
Commands while chatting: /reset (forget the conversation), /quit
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "model" / "v5"))
sys.path.insert(0, str(ROOT / "tokenizer" / "v6"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from chat_format_v7 import DEFAULT_SYSTEM, END_ID, build_prompt  # noqa: E402
from model_v5 import ZyrnexaConfigV5, ZyrnexaModelV5  # noqa: E402
from tokenizer_v6 import TOKENIZER_PATH, ZyrnexaTokenizerV6, file_sha256  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Chat with ZYRNEXA V7")
    ap.add_argument("--ckpt", default="checkpoints/v7_chat/best.pt")
    ap.add_argument("--tokenizer", default=str(TOKENIZER_PATH))
    ap.add_argument("--ask", default="", help="answer one question and exit")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--max-new", type=int, default=300)
    ap.add_argument("--no-system", action="store_true", help="chat without the default system line")
    a = ap.parse_args()
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")

    tok = ZyrnexaTokenizerV6.load(Path(a.tokenizer))
    ck = torch.load(ROOT / a.ckpt if not Path(a.ckpt).is_absolute() else Path(a.ckpt), map_location="cpu",
                    weights_only=True)
    if ck.get("tokenizer_sha256") not in (None, file_sha256(Path(a.tokenizer))):
        raise SystemExit("this checkpoint was trained with a different tokenizer")
    cfg = ZyrnexaConfigV5(**ck["config"])
    sd = ck["model"]
    # TPU-trained V7 checkpoints are UNTIED (model.to(xla) splits tok_emb/head): loading them into a tied
    # model lets head.weight silently overwrite the input embeddings, so build the model untied then.
    if "head.weight" in sd and not torch.equal(sd["tok_emb.weight"], sd["head.weight"]):
        cfg.tie_embeddings = False
    model = ZyrnexaModelV5(cfg)
    model.load_state_dict(sd)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    system = None if a.no_system else ck.get("default_system", DEFAULT_SYSTEM)

    def reply(history, question):
        ids = build_prompt(tok, history, question, cfg.context_length - a.max_new, system=system)
        x = torch.tensor([ids], device=device)
        out = model.generate(x, max_new_tokens=a.max_new, temperature=a.temperature, top_k=a.top_k, eos_id=END_ID)
        return tok.decode(out[0, x.shape[1]:].tolist()).strip()

    if a.ask:
        print(reply([], a.ask))
        return 0
    print(f"ZYRNEXA V7 chat ({ck.get('version')}, step {ck.get('step')}). /reset to start over, /quit to leave.")
    history: list[tuple[str, str]] = []
    while True:
        try:
            q = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            continue
        if q == "/quit":
            break
        if q == "/reset":
            history = []
            print("(conversation cleared)")
            continue
        ans = reply(history, q)
        print(f"ZYRNEXA: {ans}")
        history.append((q, ans))
    return 0


if __name__ == "__main__":
    sys.exit(main())
