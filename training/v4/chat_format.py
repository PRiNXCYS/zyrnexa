"""
ZYRNEXA V4 chat format - shared by fine-tuning and inference so both use
EXACTLY the same token layout.

Layout of one conversation (token ids):
    <BOS>
    "User: {question}\\nAssistant:"     <- prompt, NOT trained on (label -100)
    " {answer}" <EOS>                   <- reply, trained on
    "User: ...\\nAssistant:" " ..." <EOS>  (more turns)

The model learns to write the reply and to stop with <EOS>.
"""

from __future__ import annotations

BOS_ID, EOS_ID, PAD_ID = 2, 3, 0
IGNORE = -100


def user_prefix(text: str) -> str:
    return f"User: {text.strip()}\nAssistant:"


def assistant_text(text: str) -> str:
    return " " + text.strip()


def build_example(tok, messages: list[dict], max_len: int) -> tuple[list[int], list[int]] | None:
    """messages alternate user/assistant. Returns (ids, labels) cut at a turn boundary
    so it fits max_len, or None if not even the first exchange fits."""
    ids, labels = [BOS_ID], [IGNORE]
    turns = 0
    for i in range(0, len(messages) - 1, 2):
        u, a = messages[i], messages[i + 1]
        if u["role"] != "user" or a["role"] != "assistant":
            raise ValueError("messages must alternate user/assistant")
        p = tok.encode(user_prefix(u["content"]))
        r = tok.encode(assistant_text(a["content"])) + [EOS_ID]
        if len(ids) + len(p) + len(r) > max_len:
            break
        ids += p + r
        labels += [IGNORE] * len(p) + r
        turns += 1
    return (ids, labels) if turns else None


def build_prompt(tok, history: list[tuple[str, str]], question: str, max_len: int) -> list[int]:
    """Prompt ids for inference: earlier turns + new question, oldest turns dropped to fit."""
    new = tok.encode(user_prefix(question))
    turns = [tok.encode(user_prefix(u)) + tok.encode(assistant_text(a)) + [EOS_ID] for u, a in history]
    while turns and 1 + sum(map(len, turns)) + len(new) > max_len:
        turns.pop(0)
    ids = [BOS_ID]
    for t in turns:
        ids += t
    ids += new
    return ids[-max_len:]
