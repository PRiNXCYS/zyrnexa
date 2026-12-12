"""Writes prompt_fixtures.json: chat prompts built by training/v7/chat_format_v7.build_prompt (the source of truth)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tokenizer" / "v6"), str(ROOT / "training" / "v7")]
from chat_format_v7 import DEFAULT_SYSTEM, build_prompt  # noqa: E402
from tokenizer_v6 import ZyrnexaTokenizerV6  # noqa: E402

tok = ZyrnexaTokenizerV6.load(ROOT / "site" / "public" / "tokenizer.json")
convs = [
    ([], "Hi! Who are you?", 1024),
    ([("What is a list?", "An ordered collection."), ("And a tuple?", "Like a list, but immutable.")],
     "  Which one is faster?  ", 1024),
    ([("Show code 🐍", "def f(x):\n    return x * 2\n")], "Explain `f` line by line ✓", 1024),
    ([("a " * 40, "b " * 40), ("c " * 40, "d " * 40)], "last question here", 60),
]
out = [{"history": h, "question": q, "max_len": n, "ids": build_prompt(tok, h, q, n)} for h, q, n in convs]
(Path(__file__).parent / "prompt_fixtures.json").write_text(
    json.dumps({"system": DEFAULT_SYSTEM, "cases": out}, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", len(out), "cases")
