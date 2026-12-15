"""Code-span guard: code, commands, paths, URLs, identifiers and CVE/CWE ids are swapped for placeholders
before translation and put back after, so they pass through byte-for-byte unchanged (spec: code-safe)."""
from __future__ import annotations

import re

PLACEHOLDER = re.compile(r"\u27e6(\d+)\u27e7")  # ⟦0⟧
_SPAN = re.compile(
    r"```.*?```"                                   # fenced block
    r"|`[^`\n]+`"                                  # inline code
    r"|https?://[^\s<>\"']+"                       # URL
    r"|\b(?:CVE-\d{4}-\d{4,}|CWE-\d+|GHSA(?:-[\w]{4}){3})\b"
    r"|(?:[A-Za-z]:)?(?:[\w.-]+[/\\])+[\w.-]+"     # path (has a slash)
    r"|(?<![\w-])--?[A-Za-z][\w-]*(?==|\s|$)"     # CLI flag (start of a word: not mother-in-law)
    r"|\b\w+\(\)"                                  # call()
    r"|\b[A-Za-z_]\w*_\w+\b"                       # snake_case
    r"|\b[a-z]+[A-Z]\w*\b",                        # camelCase
    re.S)


def protect(text: str) -> tuple[str, list[str]]:
    spans: list[str] = []

    def sub(m: re.Match) -> str:
        spans.append(m.group(0))
        return f"\u27e6{len(spans) - 1}\u27e7"
    return _SPAN.sub(sub, text), spans


def restore(text: str, spans: list[str]) -> str:
    """Put spans back; any span the translation dropped is appended so code is never lost."""
    used: set[int] = set()

    def sub(m: re.Match) -> str:
        i = int(m.group(1))
        if i < len(spans):
            used.add(i)
            return spans[i]
        return ""
    out = PLACEHOLDER.sub(sub, text)
    missing = [s for i, s in enumerate(spans) if i not in used]
    return out + ("\n" + "\n".join(missing) if missing else "")
