"""Sort a licence text into ok / nd (no derivatives) / nc (non-commercial) / unknown.
ND and NC texts are excluded from training (spec)."""
from __future__ import annotations

import re

_ND = re.compile(r"no[\s_-]?deriv|\bnd\b", re.I)
_NC = re.compile(r"non[\s_-]?commercial|\bnc\b", re.I)
_RESTRICT = re.compile(r"commercial|deriv", re.I)  # any mention blocks "ok"
_OK = re.compile(r"public domain|\bcc0\b|cc[ -]?by\b|creative commons attribution|attribution[- ](sharealike|\d)", re.I)


def classify_licence(text: str) -> str:
    if _ND.search(text):
        return "nd"
    if _NC.search(text):
        return "nc"
    if _RESTRICT.search(text):
        return "unknown"
    if _OK.search(text):
        return "ok"
    return "unknown"
