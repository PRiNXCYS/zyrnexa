"""
ZYRNEXA V7 chat format - shared by fine-tuning (finetune_sft_v7.py) and chat (chat_v7.py), so both
use EXACTLY the same token layout. Uses the special tokens already in the V6 tokenizer.

One conversation (token ids):
    <BOS>
    [<|system|> {system text} <|end|>]          optional; never trained on
    <|user|> {question} <|end|>                 never trained on (label -100)
    <|assistant|> {answer} <|end|>              answer + <|end|> trained on
    <|user|> ... <|end|> <|assistant|> ... <|end|>   (more turns)

The model learns to write the answer and to stop with <|end|> (id 10).
"""
from __future__ import annotations

BOS_ID, PAD_ID = 2, 0
SYSTEM_ID, USER_ID, ASSISTANT_ID, END_ID = 7, 8, 9, 10
IGNORE = -100

# The default system line. Short on purpose: every token here costs context in every chat.
DEFAULT_SYSTEM = "You are ZYRNEXA, a small AI built from scratch by Prince. Answer clearly and honestly."


def _system(tok, system: str | None) -> list[int]:
    return [SYSTEM_ID] + tok.encode(system.strip()) + [END_ID] if system else []


def _user(tok, text: str) -> list[int]:
    return [USER_ID] + tok.encode(text.strip()) + [END_ID]


def _assistant(tok, text: str) -> list[int]:
    return [ASSISTANT_ID] + tok.encode(text.strip()) + [END_ID]


def build_example(tok, messages: list[dict], max_len: int, system: str | None = None):
    """messages alternate user/assistant. Returns (ids, labels), cut at a turn boundary so it fits
    max_len, or None if not even the first exchange fits. Labels: answer tokens + their <|end|>."""
    ids = [BOS_ID] + _system(tok, system)
    labels = [IGNORE] * len(ids)
    turns = 0
    for i in range(0, len(messages) - 1, 2):
        u, a = messages[i], messages[i + 1]
        if u["role"] != "user" or a["role"] != "assistant":
            raise ValueError("messages must alternate user/assistant")
        p = _user(tok, u["content"]) + [ASSISTANT_ID]
        r = tok.encode(a["content"].strip()) + [END_ID]
        if len(ids) + len(p) + len(r) > max_len:
            break
        ids += p + r
        labels += [IGNORE] * len(p) + r
        turns += 1
    return (ids, labels) if turns else None


def build_prompt(tok, history: list[tuple[str, str]], question: str, max_len: int,
                 system: str | None = DEFAULT_SYSTEM) -> list[int]:
    """Prompt ids for chat: system + earlier turns + the new question, ending with <|assistant|>.
    Oldest turns are dropped first when it does not fit."""
    head = [BOS_ID] + _system(tok, system)
    new = _user(tok, question) + [ASSISTANT_ID]
    turns = [_user(tok, u) + _assistant(tok, a) for u, a in history]
    while turns and len(head) + sum(map(len, turns)) + len(new) > max_len:
        turns.pop(0)
    ids = head + [t for turn in turns for t in turn] + new
    return ids[-max_len:]
