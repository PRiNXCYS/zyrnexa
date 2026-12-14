# PH Translator — Phase 1: Language Inventory + First Clean Data Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce `data/ph/inventory.csv` (every Philippine language with its data sources, licences and tier) and the first licence-clean parallel data (verse-aligned open Bibles paired with English).

**Architecture:** New folder `training/ph/` for the new bloodline (name TBD). Small single-purpose modules: language list, licence classifier, two source probes (Wikipedia, eBible), an inventory builder, and an eBible fetcher that writes aligned pairs. Network code is thin; all parsing/logic is pure and unit-tested on fixtures. Later phases (tokenizer, more sources, training, eval, browser) get their own plans once this inventory exists.

**Tech Stack:** Python 3 (repo `.venv`), stdlib `urllib`/`csv`/`zipfile`/`gzip`/`json`, pytest. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-14-ph-translator-design.md`

## Global Constraints
- Goal = every living Philippine language; tiers decided by licence-clean data.
- Major tier ISO 639-3 codes (exact): `tgl ceb ilo hil war bcl pam pag mrw mdh tsg`.
- Allowed licences: public domain, CC0, CC BY, CC BY-SA (and equivalents). **Exclude NoDerivatives and NonCommercial** texts from training.
- Attribution list kept in the repo for every used source.
- English is the other side of every pair (English source: public-domain World English Bible, eBible id `eng-web`).
- Tests run offline: `.venv/Scripts/python -m pytest -q training/ph`.
- Commits as the repo's configured git identity; no Claude co-author lines.

## Review Focus
1. Licence strings mixing terms ("CC BY-NC-ND", "Attribution-NonCommercial-NoDerivatives", odd casing) → must classify as excluded, never "ok".
2. Macro-language / alternate codes (Filipino `fil` vs Tagalog `tgl`, Bikol macro `bik` vs Central Bikol `bcl`, Wikipedia `tl`) → map to one inventory row, not duplicates.
3. Merged or missing verses in a translation (`GEN 1:1-2`, absent verses) → skipped, never mis-paired with the wrong English verse.
4. A network failure mid-download → that translation is skipped and logged; the run continues and a rerun resumes.
5. Languages with zero sources → still present in the inventory as `long_tail` (none silently dropped).

---

### Task 1: Philippine language list

**Files:**
- Create: `data/ph/languages.csv` (columns `iso3,name,major`)
- Create: `training/ph/languages.py`
- Test: `training/ph/test_ph.py`

**Interfaces:**
- Produces: `@dataclass Language(iso3: str, name: str, major: bool)`; `MAJOR: tuple[str, ...]` (the 11 codes above); `ALIASES: dict[str, str]` = `{"fil": "tgl", "tl": "tgl", "bik": "bcl"}`; `canonical(code: str) -> str`; `load_languages(path: Path = DATA_DIR / "languages.csv") -> list[Language]`.

- [ ] **Step 1: Build `languages.csv`** from Wikipedia's "Languages of the Philippines" / Ethnologue country list (ISO 639-3 codes, living indigenous languages, plus Chavacano `cbk`). Record the source and date in a header comment line `# source: ... (2026-12-14)`. `major` = 1 for the 11 major codes.

- [ ] **Step 2: Write failing tests**

```python
def test_language_list_covers_country():
    langs = languages.load_languages()
    codes = [l.iso3 for l in langs]
    assert len(langs) >= 130 and len(set(codes)) == len(codes)
    assert set(languages.MAJOR) <= set(codes)
    assert sum(l.major for l in langs) == 11

def test_canonical_aliases():
    assert languages.canonical("fil") == "tgl" and languages.canonical("tl") == "tgl"
    assert languages.canonical("bik") == "bcl" and languages.canonical("ceb") == "ceb"
```

- [ ] **Step 3:** Run `.venv/Scripts/python -m pytest -q training/ph/test_ph.py` → FAIL (module missing).
- [ ] **Step 4:** Implement `training/ph/languages.py` (skip `#` lines when reading the CSV).
- [ ] **Step 5:** Run tests → PASS. Commit `PH translator: language list`.

### Task 2: Licence classifier

**Files:** Create `training/ph/licences.py`; Test: `training/ph/test_ph.py`

**Interfaces:**
- Produces: `classify_licence(text: str) -> str` returning one of `"ok" | "nd" | "nc" | "unknown"`. ND wins over NC; any ND/NC marker beats "ok" markers; case-insensitive.

- [ ] **Step 1: Failing test**

```python
@pytest.mark.parametrize("text,want", [
    ("Public Domain", "ok"), ("CC0 1.0", "ok"), ("Creative Commons Attribution 4.0", "ok"),
    ("CC BY-SA 4.0", "ok"), ("Attribution-ShareAlike 4.0 International", "ok"),
    ("Attribution-NonCommercial-NoDerivatives 4.0", "nd"), ("CC BY-NC-ND 4.0", "nd"),
    ("cc by-nd", "nd"), ("CC BY-NC-SA 4.0", "nc"), ("Attribution-NonCommercial 4.0", "nc"),
    ("© 2019 Some Society. All rights reserved.", "unknown"), ("", "unknown"),
])
def test_classify_licence(text, want):
    assert licences.classify_licence(text) == want
```

- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement with regexes for `no ?deriv|\bnd\b|-nd\b`, `non ?commercial|\bnc\b|-nc\b`, then ok-markers `public domain|cc0|cc by(-sa)?|attribution( 4\.0|-sharealike)`. **Step 4:** Run → PASS. Commit `PH translator: licence classifier`.

### Task 3: eBible probe

**Files:** Create `training/ph/probe_ebible.py`, fixture `training/ph/fixtures/translations_sample.csv` (10 real rows incl. hil, cebulb, iloulb, yka, eng-web); Test: `training/ph/test_ph.py`

**Interfaces:**
- Consumes: `canonical`, `classify_licence`.
- Produces: `@dataclass EbibleEntry(translation_id: str, iso3: str, title: str, licence: str, licence_class: str, nt_books: int, ot_books: int)`; `parse_translations_csv(text: str) -> list[EbibleEntry]`; `fetch_translations_csv() -> str` (GET `https://ebible.org/Scriptures/translations.csv`, repo User-Agent).

- [ ] **Step 1:** Fetch the real CSV once; copy its header and the 10 rows into the fixture; pin the exact column names for id, language code, title, copyright/licence text, NT/OT book counts in module constants.
- [ ] **Step 2: Failing test**

```python
def test_parse_ebible_fixture():
    es = {e.translation_id: e for e in probe_ebible.parse_translations_csv(FIX.read_text("utf-8"))}
    assert es["hil"].iso3 == "hil" and es["hil"].licence_class == "ok"
    assert es["yka"].licence_class == "nd"
    assert es["eng-web"].licence_class == "ok" and es["eng-web"].nt_books == 27
```

- [ ] **Step 3:** Run → FAIL. **Step 4:** Implement. **Step 5:** Run → PASS. Commit `PH translator: eBible probe`.

### Task 4: Wikipedia probe

**Files:** Create `training/ph/probe_wikipedia.py`, fixture `training/ph/fixtures/sitematrix_sample.json`; Test: `training/ph/test_ph.py`

**Interfaces:**
- Produces: `parse_sitematrix(js: dict) -> list[str]` (wiki language codes with an open, non-closed Wikipedia); `wiki_iso3(code: str) -> str` (via `canonical`, plus `{"cbk-zam": "cbk"}`); `article_count(code: str) -> int` (siteinfo statistics API); `probe(langs: list[Language]) -> dict[str, int]` iso3 → articles (0 when none).

- [ ] **Step 1: Failing test**

```python
def test_sitematrix_and_codes():
    codes = probe_wikipedia.parse_sitematrix(json.loads(FIX_SM.read_text("utf-8")))
    assert "tl" in codes and "ceb" in codes and "closedwiki" not in codes
    assert probe_wikipedia.wiki_iso3("tl") == "tgl" and probe_wikipedia.wiki_iso3("cbk-zam") == "cbk"
```

- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement (sitematrix endpoint `https://meta.wikimedia.org/w/api.php?action=sitematrix&format=json`; skip entries with `closed`). **Step 4:** Run → PASS. Commit `PH translator: Wikipedia probe`.

### Task 5: Inventory builder

**Files:** Create `training/ph/inventory.py`; Test: `training/ph/test_ph.py`; Output: `data/ph/inventory.csv`, `data/ph/ATTRIBUTION.md`

**Interfaces:**
- Consumes: `Language`, `EbibleEntry`, `probe_wikipedia.probe`.
- Produces: `@dataclass InventoryRow(iso3, name, tier, wiki_articles: int, bibles_ok: list[str], bibles_excluded: list[str])`; `assign_tier(major: bool, wiki_articles: int, ok_bibles: list[EbibleEntry]) -> str` → `"major"` if major; `"mid"` if any ok bible with `nt_books >= 27` or `wiki_articles >= 5000`; else `"long_tail"`; `build_inventory(langs, wiki: dict[str,int], bibles: list[EbibleEntry]) -> list[InventoryRow]`; CLI `python training/ph/inventory.py` writes both files.

- [ ] **Step 1: Failing tests**

```python
def test_assign_tier():
    nt = EbibleEntry("x", "xxx", "t", "CC BY 4.0", "ok", 27, 0)
    assert inventory.assign_tier(True, 0, []) == "major"
    assert inventory.assign_tier(False, 0, [nt]) == "mid"
    assert inventory.assign_tier(False, 6000, []) == "mid"
    assert inventory.assign_tier(False, 100, []) == "long_tail"

def test_inventory_keeps_every_language_and_splits_licences():
    langs = [Language("hil", "Hiligaynon", True), Language("yka", "Yakan", False), Language("zzz", "None", False)]
    bib = probe_ebible.parse_translations_csv(FIX.read_text("utf-8"))
    rows = {r.iso3: r for r in inventory.build_inventory(langs, {"hil": 0}, bib)}
    assert set(rows) == {"hil", "yka", "zzz"} and rows["zzz"].tier == "long_tail"
    assert "hil" in rows["hil"].bibles_ok and "yka" in rows["yka"].bibles_excluded
```

- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** Run → PASS.
- [ ] **Step 5: Real run** `.venv/Scripts/python training/ph/inventory.py` → `inventory.csv` has one row per language in `languages.csv`; print counts per tier. Commit code + both data files `PH translator: language inventory`.

### Task 6: eBible fetch + verse alignment with English

**Files:** Create `training/ph/fetch_ebible.py`, fixture `training/ph/fixtures/vpl_sample.txt`; Test: `training/ph/test_ph.py`; Output: `data/ph/raw/bible/<iso3>__<id>.jsonl.gz`

**Interfaces:**
- Consumes: `inventory.csv` (ok bibles only), `EbibleEntry`.
- Produces: `parse_vpl(text: str) -> dict[tuple[str, int, int], str]` (lines `BOOK C:V text`; ranges like `1:1-2` and empty verses skipped); `align(src: dict, eng: dict) -> list[dict]` → records `{"ref": "GEN 1:1", "src": ..., "en": ...}` only where both sides exist; `fetch(tid: str, dest: Path) -> Path | None` (downloads `https://ebible.org/Scriptures/{tid}_vpl.zip`, returns None on network error, skips if output exists); CLI writes one gzipped jsonl per ok translation, logging skipped ids.

- [ ] **Step 1: Failing tests**

```python
def test_parse_vpl_skips_ranges_and_empty():
    v = fetch_ebible.parse_vpl("GEN 1:1 Sa sinugdan\nGEN 1:2-3 merged\nGEN 1:4 \nJHN 3:16 Kay\n")
    assert v == {("GEN", 1, 1): "Sa sinugdan", ("JHN", 3, 16): "Kay"}

def test_align_only_shared_refs():
    src = {("GEN", 1, 1): "a", ("GEN", 1, 2): "b"}
    eng = {("GEN", 1, 1): "In the beginning"}
    assert fetch_ebible.align(src, eng) == [{"ref": "GEN 1:1", "src": "a", "en": "In the beginning"}]
```

- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** Run → PASS.
- [ ] **Step 5: Real run** `.venv/Scripts/python training/ph/fetch_ebible.py` → one file per ok translation; spot-check 3 random Cebuano pairs by eye (Prince reads Bisaya). Commit code (not the raw data; add `data/ph/raw/` to `.gitignore`) `PH translator: eBible verse-aligned pairs`.
