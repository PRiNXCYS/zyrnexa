"""
ZYRNEXA V6 - corpus fetcher (PLAN_V6 P1). Runs locally (dry run) or on a
Kaggle CPU notebook (full run).

Every document goes through the same per-document pipeline:
  normalize -> min length -> [code: licence + quality filter] -> secret/PII scrub
  -> decontamination vs eval sets (13-gram) -> exact dedup within source
and is written to data/v6/raw/<source>/part-NNNNN.jsonl.gz as
  {"id","source","category","title","text","license","meta"}.
Near-duplicate (MinHash) removal across sources happens in prepare_dataset_v6.py.

Resumable: a source (or one Stack shard) is skipped when its _done marker
exists. Each source's stats + licence + download hashes go to
data/v6/raw/manifest_raw.json.

Usage (from C:\\AI\\ZYRNEXA):
  python training/v6/fetch_corpus_v6.py --list
  python training/v6/fetch_corpus_v6.py --only capec,attack --scale 0.01   (dry run)
  python training/v6/fetch_corpus_v6.py                                     (everything)
Env:
  HF_TOKEN       needed for The Stack (gated). Falls back to github-code-clean.
  ZX_DATA_DIR    output root (default <project>/data/v6)
  ZX_SCRATCH     big temporary downloads (default <ZX_DATA_DIR>/_scratch)
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import lzma
import os
import re
import sys
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(PROJECT_ROOT / "training" / "v5"))

import fetch_corpus_v5 as v5  # noqa: E402  (reuses download/normalize/html_to_text + doc sources)
from filters_v6 import (Decontaminator, code_reject_reason, license_ok,  # noqa: E402
                        load_eval_texts, scrub_secrets)

DATA_DIR = Path(os.environ.get("ZX_DATA_DIR", PROJECT_ROOT / "data" / "v6"))
RAW_DIR = DATA_DIR / "raw"
SCRATCH = Path(os.environ.get("ZX_SCRATCH", DATA_DIR / "_scratch"))
MANIFEST = RAW_DIR / "manifest_raw.json"
# V7+: skip the shards an earlier corpus already used, e.g. {"code_python": 7, "enwiki": 7}.
# Shard order is a fixed permutation, so "start at k" = "never touch the first k (incl. a partial one)".
SHARD_START: dict[str, int] = json.loads(os.environ.get("ZX_SHARD_START") or "{}")
v5.DOWNLOAD_DIR = SCRATCH / "cache"  # v5 helpers cache small downloads here
USER_AGENT = "ZYRNEXA-corpus-fetch/0.6 (research; python-urllib)"
PART_CHARS = 250_000_000  # rotate output part files every ~250M chars
SCALE = 1.0               # --scale multiplies every budget (dry runs)


def hf_token() -> str | None:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        return tok
    p = Path.home() / ".secrets" / "hf_token.txt"
    if p.exists():
        return p.read_text(encoding="utf-8").strip() or None
    try:  # Kaggle notebook secret (label with or without a stray leading space)
        from kaggle_secrets import UserSecretsClient  # type: ignore
        c = UserSecretsClient()
        for label in ("HF_TOKEN", " HF_TOKEN"):
            try:
                v = c.get_secret(label)
                if v:
                    return v.strip()
            except Exception:
                pass
    except ImportError:
        pass
    return None


def fetch(url: str, dest: Path, headers: dict | None = None, retries: int = 4) -> Path:
    """Download to dest (atomic .part). Skips if dest exists."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    err = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
            with urllib.request.urlopen(req, timeout=300) as r, part.open("wb") as out:
                total = int(r.headers.get("Content-Length") or 0)
                for chunk in iter(lambda: r.read(1 << 20), b""):
                    out.write(chunk)
            if total and part.stat().st_size != total:
                raise IOError(f"size mismatch {part.stat().st_size} != {total}")
            part.replace(dest)
            return dest
        except (urllib.error.URLError, IOError, TimeoutError) as exc:
            err = exc
            print(f"   download attempt {attempt} failed: {exc}", flush=True)
            time.sleep(5 * attempt)
    part.unlink(missing_ok=True)
    raise RuntimeError(f"could not download {url}: {err}")


def get_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read().decode("utf-8", "replace")


def sha256_file(p: Path) -> str:
    return v5.sha256_file(p)


# --------------------------------------------------------------------------
# Per-document pipeline + part writer
# --------------------------------------------------------------------------
class SourceWriter:
    def __init__(self, name: str, out_dir: Path, decon: Decontaminator, *, is_code: bool,
                 scrub: bool, min_chars: int, budget_chars: float | None, license_default: str) -> None:
        self.name, self.out_dir, self.decon = name, out_dir, decon
        self.is_code, self.scrub, self.min_chars = is_code, scrub, min_chars
        self.budget = budget_chars
        self.license_default = license_default
        self.seen: set[bytes] = set()
        self.stats: dict[str, int] = {"docs": 0, "chars": 0, "redactions": 0}
        self.part_idx, self.part_chars, self.fh = 0, 0, None
        out_dir.mkdir(parents=True, exist_ok=True)

    def full(self) -> bool:
        return self.budget is not None and self.stats["chars"] >= self.budget

    def _drop(self, reason: str) -> None:
        self.stats["drop_" + reason] = self.stats.get("drop_" + reason, 0) + 1

    def _open_part(self) -> None:
        if self.fh:
            self.fh.close()
        path = self.out_dir / f"part-{self.part_idx:05d}.jsonl.gz"
        self.fh = gzip.open(path, "wt", encoding="utf-8", newline="\n", compresslevel=6)
        self.part_idx += 1
        self.part_chars = 0

    def add(self, text: str, title: str, category: str, *, path: str = "",
            license: str | None = None, meta: dict | None = None) -> bool:
        if self.full():
            return False
        text = v5.normalize(text or "")
        if len(text) < self.min_chars:
            self._drop("short")
            return False
        if self.is_code:
            reason = code_reject_reason(text, path)
            if reason:
                self._drop(reason)
                return False
        if self.scrub:
            text, n, reason = scrub_secrets(text)
            if reason:
                self._drop(reason)
                return False
            self.stats["redactions"] += n
        if self.decon.is_contaminated(text):
            self._drop("eval_contaminated")
            return False
        h = hashlib.sha256(text.encode("utf-8")).digest()[:16]
        if h in self.seen:
            self._drop("exact_dup")
            return False
        self.seen.add(h)
        if self.fh is None or self.part_chars >= PART_CHARS:
            self._open_part()
        self.stats["docs"] += 1
        self.stats["chars"] += len(text)
        self.part_chars += len(text)
        rec = {"id": f"{self.name}-{self.stats['docs']:08d}", "source": self.name, "category": category,
               "title": title or "", "text": text, "license": license or self.license_default,
               "meta": meta or {}}
        self.fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if self.stats["docs"] % 50_000 == 0:
            print(f"   {self.name}: {self.stats['docs']:,} docs, {self.stats['chars']/1e6:,.0f}M chars", flush=True)
        return True

    def close(self) -> None:
        if self.fh:
            self.fh.close()
            self.fh = None


# --------------------------------------------------------------------------
# Code: The Stack (dedup) with github-code-clean fallback
# --------------------------------------------------------------------------
STACK_LANGS = {  # stack dir -> (char budget, github-code-clean fallback config or None)
    "python": (2.4e9, "Python-all"),
    "javascript": (0.8e9, "JavaScript-all"),
    "typescript": (0.5e9, None),
    "sql": (0.3e9, None),
    "shell": (0.25e9, None),
    "c": (0.6e9, "C-all"),
    "go": (0.5e9, None),
    # V7 part 3 (2026-11-24): the other languages people actually use, security-relevant first
    "java": (0.8e9, None), "c-sharp": (0.6e9, None), "php": (0.6e9, None), "cpp": (0.6e9, None),
    "rust": (0.4e9, None), "powershell": (0.15e9, None), "kotlin": (0.25e9, None), "swift": (0.25e9, None),
    "dart": (0.15e9, None), "r": (0.12e9, None), "html": (0.3e9, None), "css": (0.15e9, None),
}
STACK_COLS = ["content", "max_stars_repo_path", "max_stars_repo_name", "max_stars_repo_licenses",
              "max_stars_count", "ext"]


def _hf_json(url: str, token: str | None):
    h = {"User-Agent": USER_AGENT}
    if token:
        h["Authorization"] = f"Bearer {token}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120) as r:
        return json.load(r)


def stack_shards(lang: str, token: str) -> list[str]:
    files = _hf_json(f"https://huggingface.co/api/datasets/bigcode/the-stack-dedup/tree/main/data/{lang}", token)
    paths = sorted(f["path"] for f in files if f["path"].endswith(".parquet"))
    order = np.random.default_rng(6).permutation(len(paths))  # spread across the dataset, fixed
    return [paths[i] for i in order]


def run_stack_lang(lang: str, decon, token: str | None) -> dict:
    """Yields into one SourceWriter per shard so a crash loses at most one shard."""
    import pyarrow.parquet as pq
    budget, fallback = STACK_LANGS[lang]
    budget *= SCALE
    name = f"code_{lang}"
    out = RAW_DIR / name
    if token:
        shards = stack_shards(lang, token)
        base = "https://huggingface.co/datasets/bigcode/the-stack-dedup/resolve/main/"
        origin = "bigcode/the-stack-dedup (permissive licences, near-deduplicated by BigCode)"
        headers = {"Authorization": f"Bearer {token}"}
    elif fallback:
        info = _hf_json(f"https://datasets-server.huggingface.co/parquet?dataset=codeparrot/github-code-clean"
                        f"&config={fallback}", None)
        shards = [f["url"] for f in info["parquet_files"]]
        base, headers = "", {}
        origin = f"codeparrot/github-code-clean {fallback} (HF_TOKEN missing -> fallback)"
    else:
        print(f"   SKIP {name}: needs HF_TOKEN (The Stack is gated) and has no fallback")
        return {}
    start = SHARD_START.get(name, 0)
    if start:
        print(f"   {name}: skipping the first {start} shards (used by an earlier corpus)", flush=True)
    total = {"docs": 0, "chars": 0}
    downloads = []
    for i, shard in enumerate(shards[start:], start):
        done = out / f"_done_{i:04d}.json"
        if done.exists():
            st = json.loads(done.read_text())
            total["docs"] += st["docs"]
            total["chars"] += st["chars"]
            downloads.append(st["download"])
            if total["chars"] >= budget:
                break
            continue
        if total["chars"] >= budget:
            break
        print(f"   {name} shard {i}: {shard.split('/')[-1]}", flush=True)
        local = fetch(base + shard, SCRATCH / name / Path(shard).name, headers)
        dl = {"file": shard, "bytes": local.stat().st_size, "sha256": sha256_file(local)}
        w = SourceWriter(name, out / f"shard-{i:04d}", decon, is_code=True, scrub=True, min_chars=100,
                         budget_chars=budget - total["chars"], license_default="")
        pf = pq.ParquetFile(local)
        cols = STACK_COLS if token else ["code", "path", "repo_name", "license"]
        for batch in pf.iter_batches(batch_size=1000, columns=cols):
            d = batch.to_pydict()
            if token:
                rows = zip(d["content"], d["max_stars_repo_path"], d["max_stars_repo_name"],
                           d["max_stars_repo_licenses"], d["max_stars_count"])
            else:
                rows = ((c, p, r, [l], None) for c, p, r, l in zip(d["code"], d["path"], d["repo_name"], d["license"]))
            for content, path, repo, lics, stars in rows:
                if not license_ok(lics, deny_only=bool(token)):
                    w._drop("license")
                    continue
                w.add(content, path, f"code_{lang}", path=path, license=",".join(lics or []),
                      meta={"repo": repo, "path": path, "stars": stars})
            if w.full():
                break
        w.close()
        pf.close()  # Windows: release the file before unlink
        st = {**w.stats, "download": dl}
        done.write_text(json.dumps(st))
        total["docs"] += w.stats["docs"]
        total["chars"] += w.stats["chars"]
        downloads.append(dl)
        local.unlink(missing_ok=True)  # keep scratch small
        print(f"   {name}: {total['chars']/1e6:,.0f}M / {budget/1e6:,.0f}M chars", flush=True)
    drops: dict[str, int] = {}
    for f in out.glob("_done_*.json"):
        for k, v in json.loads(f.read_text()).items():
            if k.startswith("drop_") or k == "redactions":
                drops[k] = drops.get(k, 0) + v
    return {"origin": origin, "license": "permissive SPDX allow-list, per-file in record",
            "license_url": "https://huggingface.co/datasets/bigcode/the-stack-dedup",
            "downloads": downloads, "documents": total["docs"], "characters": total["chars"], **drops}


# --------------------------------------------------------------------------
# Prose: English Wikipedia (budgeted, shards in fixed random order)
# --------------------------------------------------------------------------
def src_enwiki(w: SourceWriter, dl: list) -> None:
    import pyarrow.parquet as pq
    n = 41
    for idx in np.random.default_rng(7).permutation(n)[SHARD_START.get("enwiki", 0):]:
        if w.full():
            return
        fn = f"train-{idx:05d}-of-{n:05d}.parquet"
        local = fetch("https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.en/" + fn,
                      SCRATCH / "enwiki" / fn)
        dl.append({"file": fn, "bytes": local.stat().st_size, "sha256": sha256_file(local)})
        pf = pq.ParquetFile(local)
        for batch in pf.iter_batches(batch_size=2000, columns=["title", "text", "url"]):
            d = batch.to_pydict()
            for title, text, url in zip(d["title"], d["text"], d["url"]):
                w.add(text, title, "general_language", meta={"url": url})
            if w.full():
                break
        pf.close()
        local.unlink(missing_ok=True)


# --------------------------------------------------------------------------
# Security sources
# --------------------------------------------------------------------------
def src_nvd(w: SourceWriter, dl: list) -> None:
    """NVD CVE records (public domain) via fkie-cad/nvd-json-data-feeds. Streamed item by item."""
    local = fetch("https://github.com/fkie-cad/nvd-json-data-feeds/releases/latest/download/CVE-all.json.xz",
                  SCRATCH / "cache" / "CVE-all.json.xz")
    dl.append({"file": local.name, "bytes": local.stat().st_size, "sha256": sha256_file(local)})
    buf: list[str] = []
    inside = False
    with lzma.open(local, "rt", encoding="utf-8") as f:
        for line in f:
            if not inside:
                if line.rstrip() == "    {":
                    inside, buf = True, [line]
                continue
            buf.append(line)
            if line.rstrip() in ("    }", "    },"):
                inside = False
                item = json.loads("".join(buf).rstrip().rstrip(","))
                _nvd_doc(w, item)
                if w.full():
                    return


def _nvd_doc(w: SourceWriter, it: dict) -> None:
    if str(it.get("vulnStatus", "")).lower() == "rejected":
        w._drop("rejected")
        return
    desc = next((d["value"] for d in it.get("descriptions", []) if d.get("lang") == "en"), "")
    if not desc or desc.startswith("** REJECT"):
        w._drop("rejected")
        return
    parts = [f"{it['id']}", f"Published: {it.get('published', '')[:10]}", "", desc.strip()]
    cwes = sorted({d["value"] for wk in it.get("weaknesses", []) for d in wk.get("description", [])
                   if d.get("value", "").startswith("CWE-")})
    if cwes:
        parts.append("Weakness: " + ", ".join(cwes))
    m = it.get("metrics", {})
    for key in ("cvssMetricV31", "cvssMetricV30", "cvssMetricV40", "cvssMetricV2"):
        if m.get(key):
            c = m[key][0]
            cd = c.get("cvssData", {})
            sev = cd.get("baseSeverity") or c.get("baseSeverity", "")
            parts.append(f"CVSS {cd.get('version', '')}: {cd.get('baseScore', '')} {sev} ({cd.get('vectorString', '')})")
            break
    w.add("\n".join(parts), it["id"], "cybersecurity", meta={"cve": it["id"]})


def src_capec(w: SourceWriter, dl: list) -> None:
    local = fetch("https://capec.mitre.org/data/xml/capec_latest.xml", SCRATCH / "cache" / "capec_latest.xml")
    dl.append({"file": local.name, "bytes": local.stat().st_size, "sha256": sha256_file(local)})
    ns = {"c": "http://capec.mitre.org/capec-3"}
    root = ET.parse(local).getroot()

    def txt(el) -> str:
        return re.sub(r"[ \t]+", " ", "".join(el.itertext())).strip() if el is not None else ""

    for ap in root.iterfind(".//c:Attack_Pattern", ns):
        if ap.get("Status") == "Deprecated":
            continue
        parts = [f"CAPEC-{ap.get('ID')}: {ap.get('Name')}", "", txt(ap.find("c:Description", ns))]
        ext = txt(ap.find("c:Extended_Description", ns))
        if ext:
            parts.append(ext)
        for tag, label in (("c:Likelihood_Of_Attack", "Likelihood"), ("c:Typical_Severity", "Severity")):
            v = txt(ap.find(tag, ns))
            if v:
                parts.append(f"{label}: {v}")
        steps = [f"  {txt(s.find('c:Step', ns))}. [{txt(s.find('c:Phase', ns))}] {txt(s.find('c:Description', ns))}"
                 for s in ap.iterfind("c:Execution_Flow/c:Attack_Step", ns)]
        if steps:
            parts.append("\nExecution flow:\n" + "\n".join(steps))
        for tag, label in (("c:Prerequisites/c:Prerequisite", "Prerequisites"),
                           ("c:Mitigations/c:Mitigation", "Mitigations"),
                           ("c:Example_Instances/c:Example", "Examples")):
            items = [txt(e) for e in ap.iterfind(tag, ns) if txt(e)]
            if items:
                parts.append(f"\n{label}:\n" + "\n".join("  - " + i for i in items))
        cwes = [f"CWE-{r.get('CWE_ID')}" for r in ap.iterfind("c:Related_Weaknesses/c:Related_Weakness", ns)]
        if cwes:
            parts.append("\nRelated weaknesses: " + ", ".join(cwes))
        w.add("\n".join(parts), f"CAPEC-{ap.get('ID')}", "cybersecurity")


def src_attack(w: SourceWriter, dl: list) -> None:
    local = fetch("https://raw.githubusercontent.com/mitre/cti/master/enterprise-attack/enterprise-attack.json",
                  SCRATCH / "cache" / "enterprise-attack.json")
    dl.append({"file": local.name, "bytes": local.stat().st_size, "sha256": sha256_file(local)})
    objs = json.loads(local.read_text(encoding="utf-8"))["objects"]
    kinds = {"attack-pattern": "Technique", "course-of-action": "Mitigation", "intrusion-set": "Group",
             "malware": "Software (malware)", "tool": "Software (tool)", "x-mitre-tactic": "Tactic"}
    for o in objs:
        if o.get("type") not in kinds or o.get("revoked") or o.get("x_mitre_deprecated"):
            continue
        ext_id = next((r.get("external_id") for r in o.get("external_references", [])
                       if r.get("source_name") == "mitre-attack"), "")
        desc = re.sub(r"\(Citation:[^)]*\)", "", o.get("description", "")).strip()
        parts = [f"MITRE ATT&CK {kinds[o['type']]} {ext_id}: {o.get('name', '')}", "", desc]
        if o.get("kill_chain_phases"):
            parts.append("Tactics: " + ", ".join(p["phase_name"] for p in o["kill_chain_phases"]))
        if o.get("x_mitre_platforms"):
            parts.append("Platforms: " + ", ".join(o["x_mitre_platforms"]))
        if o.get("x_mitre_detection"):
            parts.append("\nDetection:\n" + re.sub(r"\(Citation:[^)]*\)", "", o["x_mitre_detection"]).strip())
        w.add("\n".join(parts), f"{ext_id} {o.get('name', '')}", "cybersecurity", meta={"attack_id": ext_id})


def _zip_markdown(url: str, cache_name: str, keep: Callable[[str], bool], dl: list) -> Iterator[tuple[str, str]]:
    local = fetch(url, SCRATCH / "cache" / cache_name)
    dl.append({"file": cache_name, "bytes": local.stat().st_size, "sha256": sha256_file(local)})
    with zipfile.ZipFile(local) as z:
        for n in sorted(z.namelist()):
            if keep(n):
                t = v5.decode_bytes(z.read(n))
                if t:
                    yield n, t


def src_owasp_wstg(w: SourceWriter, dl: list) -> None:
    for n, t in _zip_markdown("https://github.com/OWASP/wstg/archive/refs/heads/master.zip", "wstg.zip",
                              lambda n: "/document/" in n and n.endswith(".md"), dl):
        w.add(t, n.split("/")[-1][:-3].replace("-", " "), "cybersecurity", meta={"path": n})


def src_owasp_asvs(w: SourceWriter, dl: list) -> None:
    for n, t in _zip_markdown("https://github.com/OWASP/ASVS/archive/refs/heads/master.zip", "asvs.zip",
                              lambda n: "/en/" in n and n.endswith(".md"), dl):
        w.add(t, n.split("/")[-1][:-3], "cybersecurity", meta={"path": n})


def src_sigma(w: SourceWriter, dl: list) -> None:
    for n, t in _zip_markdown("https://github.com/SigmaHQ/sigma/archive/refs/heads/master.zip", "sigma.zip",
                              lambda n: "/rules" in n and n.endswith(".yml"), dl):
        title = re.search(r"^title:\s*(.+)$", t, re.M)
        w.add("# Sigma detection rule\n" + t, title.group(1) if title else n, "cybersecurity", meta={"path": n})


# --------------------------------------------------------------------------
# Networking: all current RFCs (individual downloads, polite)
# --------------------------------------------------------------------------
def src_rfc_all(w: SourceWriter, dl: list) -> None:
    idx = fetch("https://www.rfc-editor.org/rfc-index.xml", SCRATCH / "cache" / "rfc-index.xml")
    dl.append({"file": idx.name, "bytes": idx.stat().st_size, "sha256": sha256_file(idx)})
    ns = {"r": "https://www.rfc-editor.org/rfc-index"}
    root = ET.parse(idx).getroot()
    if not root.tag.startswith("{https://www.rfc-editor.org/rfc-index}"):
        ns = {"r": root.tag[1:].split("}")[0]}
    nums = []
    for e in root.iterfind("r:rfc-entry", ns):
        if e.find("r:obsoleted-by", ns) is not None:
            continue
        fmts = {f.text for f in e.iterfind("r:format/r:file-format", ns)}
        status = (e.findtext("r:current-status", "", ns) or "").upper()
        if not fmts & {"ASCII", "TEXT", "TXT"}:
            continue
        if status in ("HISTORIC", "UNKNOWN"):
            continue
        nums.append((int(e.findtext("r:doc-id", "", ns)[3:]), e.findtext("r:title", "", ns)))
    print(f"   rfc_all: {len(nums)} current RFCs to fetch", flush=True)
    if SCALE < 1:
        nums = nums[::max(1, int(1 / SCALE))]
    for num, title in nums:
        if w.full():
            return
        try:
            t = get_text(f"https://www.rfc-editor.org/rfc/rfc{num}.txt")
        except Exception as exc:  # one missing RFC must not kill the run
            w._drop("download_error")
            print(f"   rfc{num}: {exc}")
            continue
        w.add(v5.clean_rfc(t), f"RFC {num}: {title}", "networking", meta={"rfc": num})
        time.sleep(0.15)


# --------------------------------------------------------------------------
# Stack Exchange (CC BY-SA 4.0): question + up to 3 good answers per doc
# --------------------------------------------------------------------------
def _stackexchange(site: str, w: SourceWriter, dl: list) -> None:
    import py7zr
    arc = fetch(f"https://archive.org/download/stackexchange/{site}.7z", SCRATCH / "se" / f"{site}.7z")
    dl.append({"file": arc.name, "bytes": arc.stat().st_size, "sha256": sha256_file(arc)})
    xdir = SCRATCH / "se" / site
    posts = xdir / "Posts.xml"
    if not posts.exists():
        with py7zr.SevenZipFile(arc) as z:
            z.extract(path=xdir, targets=["Posts.xml"])
    qs: dict[int, dict] = {}
    answers: dict[int, list] = {}
    for _, el in ET.iterparse(posts, events=("end",)):
        if el.tag != "row":
            continue
        a = el.attrib
        kind, score = a.get("PostTypeId"), int(a.get("Score", "0"))
        if kind == "1" and score >= 1:
            qs[int(a["Id"])] = {"title": a.get("Title", ""), "body": a.get("Body", ""), "score": score,
                                "tags": a.get("Tags", ""), "accepted": int(a.get("AcceptedAnswerId", "0") or 0)}
        elif kind == "2" and score >= 1:
            answers.setdefault(int(a["ParentId"]), []).append((int(a["Id"]), score, a.get("Body", "")))
        el.clear()
    print(f"   {site}: {len(qs):,} questions, {sum(map(len, answers.values())):,} answers parsed", flush=True)
    for qid, q in qs.items():
        ans = answers.get(qid)
        if not ans:
            continue
        ans.sort(key=lambda x: (x[0] != q["accepted"], -x[1]))
        tags = ", ".join(t for t in re.split(r"[<>|]", q["tags"]) if t)
        parts = [f"Title: {q['title']}", f"Tags: {tags}" if tags else "", "", "Question:",
                 v5.html_to_text(q["body"])]
        for aid, score, body in ans[:3]:
            label = "Accepted answer" if aid == q["accepted"] else "Answer"
            parts += ["", f"{label} (score {score}):", v5.html_to_text(body)]
        w.add("\n".join(p for p in parts if p is not None), q["title"], "code_qa",
              meta={"site": site, "question_id": qid, "url": f"https://{site}/q/{qid}"})
        if w.full():
            break
    posts.unlink(missing_ok=True)
    arc.unlink(missing_ok=True)


def se_source(site: str) -> Callable:
    return lambda w, dl: _stackexchange(site, w, dl)


# --------------------------------------------------------------------------
# Reused V5 document sources (already tested in V5)
# --------------------------------------------------------------------------
def v5_source(fn: Callable) -> Callable:
    def run(w: SourceWriter, dl: list) -> None:
        paths: list[Path] = []
        for doc in fn(paths):
            w.add(doc["text"], doc["title"], doc["category"])
            if w.full():
                break
        dl.extend({"file": p.name, "bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in paths)
    return run


# --------------------------------------------------------------------------
# Registry: name -> (fn, licence, licence_url, origin, budget_chars|None, scrub, min_chars)
# --------------------------------------------------------------------------
CC_BY_SA = "https://creativecommons.org/licenses/by-sa/4.0/"
SOURCES: dict[str, tuple] = {
    "enwiki": (src_enwiki, "CC BY-SA 4.0 (and GFDL)", CC_BY_SA,
               "wikimedia/wikipedia 20231101.en, shards in fixed random order", 2.8e9, False, 300),
    "simplewiki": (v5_source(v5.src_simplewiki), "CC BY-SA 4.0 (and GFDL)", CC_BY_SA,
                   "wikimedia/wikipedia 20231101.simple", None, False, 200),
    "nvd_cve": (src_nvd, "Public domain (US Gov, NVD)", "https://nvd.nist.gov/general/faq",
                "fkie-cad/nvd-json-data-feeds CVE-all.json.xz (mirror of NVD API 2.0)", None, False, 120),
    "mitre_cwe": (v5_source(v5.src_mitre_cwe), "MITRE CWE Terms of Use", "https://cwe.mitre.org/about/termsofuse.html",
                  "cwe.mitre.org cwec_latest.xml.zip", None, False, 200),
    "capec": (src_capec, "MITRE CAPEC Terms of Use", "https://capec.mitre.org/about/termsofuse.html",
              "capec.mitre.org capec_latest.xml", None, False, 200),
    "attack": (src_attack, "MITRE ATT&CK Terms of Use (royalty-free)", "https://attack.mitre.org/resources/legal-and-branding/terms-of-use/",
               "github.com/mitre/cti enterprise-attack.json", None, False, 150),
    "owasp": (v5_source(v5.src_owasp), "CC BY-SA 4.0", CC_BY_SA, "OWASP Cheat Sheet Series", None, True, 200),
    "owasp_wstg": (src_owasp_wstg, "CC BY-SA 4.0", CC_BY_SA, "OWASP Web Security Testing Guide (GitHub master)", None, True, 200),
    "owasp_asvs": (src_owasp_asvs, "CC BY-SA 4.0", CC_BY_SA, "OWASP ASVS (GitHub master, English)", None, True, 200),
    "sigma": (src_sigma, "Detection Rule License 1.1 (attribution)", "https://github.com/SigmaHQ/Detection-Rule-License",
              "SigmaHQ/sigma rules", None, True, 150),
    "rfc_all": (src_rfc_all, "IETF Trust Legal Provisions (BCP 78)", "https://trustee.ietf.org/documents/trust-legal-provisions/",
                "rfc-editor.org: every non-obsoleted, non-historic RFC (txt)", None, False, 300),
    "python_docs": (v5_source(v5.src_python_docs), "PSF License", "https://docs.python.org/3/license.html",
                    "docs.python.org plain-text archive", None, False, 200),
    "cpython_lib": (v5_source(v5.src_cpython_lib), "PSF License Version 2", "https://docs.python.org/3/license.html",
                    "CPython source Lib/", None, True, 200),
    "postgres": (v5_source(v5.src_postgres), "PostgreSQL License", "https://www.postgresql.org/about/licence/",
                 "PostgreSQL docs + regression SQL", None, False, 200),
    "nodejs_docs": (v5_source(v5.src_nodejs_docs), "MIT", "https://github.com/nodejs/node/blob/main/LICENSE",
                    "Node.js API docs", None, False, 200),
}
SE_SITES_V6 = ("security.stackexchange.com", "unix.stackexchange.com", "serverfault.com", "dba.stackexchange.com")
# V7 part 2: Stack Exchange sites V6 never used (all verified on archive.org 2026-11-20)
SE_SITES_V7 = ("askubuntu.com", "superuser.com", "codereview.stackexchange.com",
               "softwareengineering.stackexchange.com", "crypto.stackexchange.com",
               "reverseengineering.stackexchange.com", "networkengineering.stackexchange.com",
               "cs.stackexchange.com", "devops.stackexchange.com")
for _site in SE_SITES_V6 + SE_SITES_V7:
    SOURCES["se_" + _site.split(".")[0]] = (se_source(_site), "CC BY-SA 4.0", CC_BY_SA,
                                            f"archive.org/details/stackexchange {_site}.7z", None, True, 200)
CODE_SOURCES = [f"code_{l}" for l in STACK_LANGS]
ALL = CODE_SOURCES + list(SOURCES)


def run_doc_source(name: str, decon) -> dict:
    fn, lic, lic_url, origin, budget, scrub, min_chars = SOURCES[name]
    out = RAW_DIR / name
    w = SourceWriter(name, out, decon, is_code=False, scrub=scrub, min_chars=min_chars,
                     budget_chars=(budget * SCALE if budget else (None if SCALE >= 1 else 5e7 * SCALE)),
                     license_default=lic)
    dl: list = []
    try:
        fn(w, dl)
    finally:
        w.close()
    return {"origin": origin, "license": lic, "license_url": lic_url, "downloads": dl,
            "documents": w.stats["docs"], "characters": w.stats["chars"],
            **{k: v for k, v in w.stats.items() if k not in ("docs", "chars")}}


def main() -> int:
    global SCALE
    ap = argparse.ArgumentParser(description="Fetch ZYRNEXA V6 raw corpus")
    ap.add_argument("--only", default="", help="comma list; default all")
    ap.add_argument("--skip", default="", help="comma list to skip")
    ap.add_argument("--scale", type=float, default=1.0, help="budget multiplier (dry run e.g. 0.01)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--force", action="store_true", help="rebuild sources that already have _done")
    a = ap.parse_args()
    if a.list:
        print("\n".join(ALL))
        return 0
    SCALE = a.scale
    wanted = [s for s in (a.only.split(",") if a.only else ALL) if s]
    wanted = [s for s in wanted if s not in set(a.skip.split(","))]
    bad = [s for s in wanted if s not in ALL]
    if bad:
        print(f"unknown sources {bad}; valid: {ALL}")
        return 2
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    evals = load_eval_texts(PROJECT_ROOT)
    decon = Decontaminator(evals)
    print(f"decontamination index: {len(evals)} eval texts, {decon.size:,} n-grams", flush=True)
    token = hf_token()
    print("HF token:", "found" if token else "MISSING (code falls back to github-code-clean)", flush=True)
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {"sources": {}}
    manifest.update({"version": "ZYRNEXA_V6_RAW", "scale": SCALE, "eval_texts": len(evals)})
    failures = []
    for name in wanted:
        done = RAW_DIR / name / "_done.json"
        if done.exists() and not a.force:
            print(f"-> {name}: already done, skipping", flush=True)
            continue
        if a.force and (RAW_DIR / name).exists():
            import shutil
            shutil.rmtree(RAW_DIR / name)
        print(f"-> {name}", flush=True)
        t0 = time.time()
        try:
            entry = (run_stack_lang(name[5:], decon, token) if name in CODE_SOURCES
                     else run_doc_source(name, decon))
        except Exception as exc:
            import traceback
            traceback.print_exc()
            failures.append(name)
            print(f"   FAILED {name}: {type(exc).__name__}: {exc}", flush=True)
            continue
        if not entry:
            continue
        entry["retrieved_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        entry["seconds"] = round(time.time() - t0)
        manifest["sources"][name] = entry
        done.parent.mkdir(parents=True, exist_ok=True)
        done.write_text(json.dumps(entry, indent=1))
        MANIFEST.write_text(json.dumps(manifest, indent=1))
        drops = {k: v for k, v in entry.items() if k.startswith("drop_")}
        print(f"   {entry['documents']:,} docs | {entry['characters']/1e6:,.1f}M chars | "
              f"{entry['seconds']}s | drops {drops}", flush=True)
    print("\nsource              docs      chars(M)")
    for n, e in manifest["sources"].items():
        print(f"{n:<18}{e['documents']:>9,}{e['characters']/1e6:>12,.1f}")
    print(f"TOTAL {sum(e['characters'] for e in manifest['sources'].values())/1e9:.2f}G chars")
    if failures:
        print("FAILED:", failures)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
