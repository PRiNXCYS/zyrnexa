"""Build data/ph/inventory.csv: every Philippine language, its sources, licences and tier.
Run: .venv/Scripts/python training/ph/inventory.py"""
from __future__ import annotations

import csv
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_ebible  # noqa: E402
import probe_wikipedia  # noqa: E402
from languages import DATA_DIR, Language, load_languages  # noqa: E402
from probe_ebible import EbibleEntry  # noqa: E402

MID_WIKI_ARTICLES = 5000


@dataclass
class InventoryRow:
    iso3: str
    name: str
    tier: str
    wiki_articles: int
    bibles_ok: list[str] = field(default_factory=list)
    bibles_excluded: list[str] = field(default_factory=list)


def assign_tier(major: bool, wiki_articles: int, ok_bibles: list[EbibleEntry]) -> str:
    if major:
        return "major"
    if any(b.nt_books >= 27 for b in ok_bibles) or wiki_articles >= MID_WIKI_ARTICLES:
        return "mid"
    return "long_tail"


def build_inventory(langs: list[Language], wiki: dict[str, int], bibles: list[EbibleEntry]) -> list[InventoryRow]:
    rows = []
    for l in langs:
        mine = [b for b in bibles if b.iso3 == l.iso3]
        ok = [b for b in mine if b.licence_class == "ok"]
        arts = wiki.get(l.iso3, 0)
        rows.append(InventoryRow(l.iso3, l.name, assign_tier(l.major, arts, ok), arts,
                                 [b.translation_id for b in ok],
                                 [b.translation_id for b in mine if b.licence_class != "ok"]))
    return rows


def write(rows: list[InventoryRow], bibles: list[EbibleEntry], out_dir: Path = DATA_DIR) -> None:
    with open(out_dir / "inventory.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["iso3", "name", "tier", "wiki_articles", "bibles_ok", "bibles_excluded"])
        for r in rows:
            w.writerow([r.iso3, r.name, r.tier, r.wiki_articles, " ".join(r.bibles_ok), " ".join(r.bibles_excluded)])
    used = {t for r in rows for t in r.bibles_ok} | {"eng-web"}
    by_id = {b.translation_id: b for b in bibles}
    lines = ["# Attribution: sources used for the PH translator", "",
             "## eBible.org (https://ebible.org)"] + \
            [f"- {t}: {by_id[t].title} ({by_id[t].licence})" for t in sorted(used)] + \
            ["", "## Wikipedia (CC BY-SA 4.0), language editions listed in inventory.csv"]
    (out_dir / "ATTRIBUTION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    langs = load_languages()
    bibles = probe_ebible.parse_translations_csv(probe_ebible.fetch_translations_csv())
    wiki = probe_wikipedia.probe(langs)
    rows = build_inventory(langs, wiki, bibles)
    write(rows, bibles)
    print("languages", len(rows), dict(Counter(r.tier for r in rows)))


if __name__ == "__main__":
    main()
