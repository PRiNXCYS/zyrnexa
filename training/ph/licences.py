"""Sort a licence text into ok / nd (no derivatives) / nc (non-commercial) / unknown.
ND and NC texts are excluded from training (spec)."""
from __future__ import annotations

import re

_ND = re.compile(r"no ?deriv|\bnd\b", re.I)
_NC = re.compile(r"non ?commercial|\bnc\b", re.I)
_OK = re.compile(r"public domain|\bcc0\b|cc[ -]?by\b|creative commons attribution|attribution[- ](sharealike|\d)", re.I)


def classify_licence(text: str) -> str:
    if _ND.search(text):
        return "nd"
    if _NC.search(text):
        return "nc"
    if _OK.search(text):
        return "ok"
    return "unknown"
