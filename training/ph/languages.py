"""The list of living Philippine languages (ISO 639-3) for the PH translator."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "ph"
MAJOR: tuple[str, ...] = ("tgl", "ceb", "ilo", "hil", "war", "bcl", "pam", "pag", "mrw", "mdh", "tsg")
ALIASES: dict[str, str] = {"fil": "tgl", "tl": "tgl", "bik": "bcl"}


@dataclass
class Language:
    iso3: str
    name: str
    major: bool


def canonical(code: str) -> str:
    code = code.strip().lower()
    return ALIASES.get(code, code)


def load_languages(path: Path = DATA_DIR / "languages.csv") -> list[Language]:
    with open(path, encoding="utf-8") as f:
        rows = csv.DictReader(line for line in f if not line.startswith("#"))
        return [Language(r["iso3"], r["name"], r["major"] == "1") for r in rows]
