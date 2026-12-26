"""What the app remembers between runs, in ~/.zyrnexa/settings.json. Bad or missing values fall back quietly."""
from __future__ import annotations

import json
from pathlib import Path

DEFAULTS = {"mode": "code", "temp": 0.7, "max": 200, "theme": "neon", "fade": False, "tried": []}


def folder() -> Path:
    return Path.home() / ".zyrnexa"


def load(themes) -> dict:
    out = dict(DEFAULTS, tried=[])
    try:
        got = json.loads((folder() / "settings.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return out
    if not isinstance(got, dict):
        return out

    def number(v, lo, hi):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and lo <= v <= hi

    good = {
        "mode": lambda v: v in ("code", "text"),  # chat needs its own model, so it is never the start mode
        "temp": lambda v: number(v, 0, 2),
        "max": lambda v: number(v, 1, 512) and v == int(v),
        "theme": lambda v: isinstance(v, str) and v in themes,
        "fade": lambda v: isinstance(v, bool),
        "tried": lambda v: isinstance(v, list) and all(isinstance(x, str) for x in v),
    }
    out.update({k: got[k] for k, ok in good.items() if k in got and ok(got[k])})
    out["max"] = int(out["max"])
    return out


def save(settings: dict) -> None:
    try:
        folder().mkdir(exist_ok=True)
        tmp = folder() / "settings.tmp"
        tmp.write_text(json.dumps(settings, indent=1), encoding="utf-8")
        tmp.replace(folder() / "settings.json")
    except OSError:
        pass  # forgetting a setting is better than stopping the session
