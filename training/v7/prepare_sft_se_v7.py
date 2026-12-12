"""
ZYRNEXA V7 chat data, part 2: Stack Exchange question -> answer pairs (human-written, CC BY-SA 4.0).

Each pair is one real question and ONE human answer (the accepted one, or a clearly top-voted one).
Strict filters, because a chat model copies the style of what it is tuned on:
  * question score >= MIN_Q_SCORE, not closed, no images (the model cannot see them)
  * answer: accepted with score >= MIN_A_SCORE, or the top answer with score >= MIN_TOP_SCORE
  * lengths: question 40..2,000 chars, answer 120..3,000 chars; not mostly links
  * code keeps its layout: <pre> becomes a ``` block and inline <code> becomes `code`
  * at most PER_SITE pairs per site, best-scored first
Train/validation split by question id. Every record keeps its source URL for attribution (CC BY-SA
requires it; the URL is never trained on). Self-contained on purpose: runs as a Kaggle kernel
(the 7z dumps are several GB, too big for the laptop).

Output: data/v7/sft_se/{train,validation}.jsonl + manifest_sft_se.json
Usage:  python training/v7/prepare_sft_se_v7.py [--out DIR] [--per-site N] [--sites a,b,...]
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import shutil
import sys
import time
import unicodedata
import urllib.request
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path

SITES = ("security.stackexchange.com", "unix.stackexchange.com", "serverfault.com", "askubuntu.com",
         "superuser.com", "networkengineering.stackexchange.com", "codereview.stackexchange.com",
         "softwareengineering.stackexchange.com", "crypto.stackexchange.com", "dba.stackexchange.com",
         "devops.stackexchange.com", "reverseengineering.stackexchange.com", "cs.stackexchange.com")
PER_SITE = 1500
MIN_Q_SCORE, MIN_A_SCORE, MIN_TOP_SCORE = 3, 3, 8
Q_CHARS, A_CHARS = (40, 2000), (120, 3000)
VAL_PER_MILLE = 30
# answers that mostly point elsewhere or talk about other posts teach nothing useful
BAD_ANSWER = re.compile(r"^\s*(see|look at|check)\s+(this|here|the link)|possible duplicate|as (others|@\w+) (said|mentioned)",
                        re.I)
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL.sub("", text)
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


class MarkdownText(HTMLParser):
    """Stack Exchange HTML -> plain text with Markdown code: <pre> -> ``` block, <code> -> `x`, <li> -> '- '."""
    BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "table", "blockquote", "hr"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.pre = 0
        self.code = 0

    def handle_starttag(self, tag, attrs):
        if tag == "pre":
            self.pre += 1
            self.parts.append("\n```\n")
        elif tag == "code" and not self.pre:
            self.code += 1
            self.parts.append("`")
        elif tag in self.BLOCK:
            self.parts.append("\n")
            if tag == "li":
                self.parts.append("- ")
            elif tag == "blockquote":
                self.parts.append("> ")

    def handle_endtag(self, tag):
        if tag == "pre" and self.pre:
            self.pre -= 1
            self.parts.append("\n```\n")
        elif tag == "code" and self.code:
            self.code -= 1
            self.parts.append("`")
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        self.parts.append(data if self.pre else re.sub(r"\s+", " ", data))

    def text(self) -> str:
        out, in_fence = [], False
        for line in "".join(self.parts).split("\n"):
            if line.strip() == "```":
                if in_fence:
                    while out and not out[-1].strip():  # no blank lines before a closing fence
                        out.pop()
                in_fence = not in_fence
                out.append("```")
            else:
                out.append(line.rstrip() if in_fence else line.strip())
        text = "\n".join(out)
        return re.sub(r"^- *\n+(?=\S)", "- ", text, flags=re.M)  # "<li><p>x" -> "- x"


def to_text(raw: str) -> str:
    p = MarkdownText()
    p.feed(raw)
    p.close()
    t = html.unescape(p.text())
    t = re.sub(r"```\n+```", "", t)                    # empty code blocks
    return normalize(re.sub(r"\n```\n*\Z", "\n```", t))


def fetch(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "zyrnexa-sft/1.0 (research)"})
            with urllib.request.urlopen(req, timeout=120) as r, open(dest.with_suffix(".part"), "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            dest.with_suffix(".part").rename(dest)
            return dest
        except Exception as exc:  # flaky archive.org: retry
            print(f"   download retry {attempt + 1}: {exc}", flush=True)
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"could not download {url}")


def site_pairs(site: str, scratch: Path, per_site: int) -> tuple[list[dict], dict]:
    import py7zr
    arc = fetch(f"https://archive.org/download/stackexchange/{site}.7z", scratch / f"{site}.7z")
    xdir = scratch / site
    with py7zr.SevenZipFile(arc) as z:
        z.extract(path=xdir, targets=["Posts.xml"])
    posts = xdir / "Posts.xml"
    qs: dict[int, dict] = {}
    answers: dict[int, list] = {}
    for _, el in ET.iterparse(posts, events=("end",)):
        if el.tag != "row":
            continue
        a = el.attrib
        kind, score = a.get("PostTypeId"), int(a.get("Score", "0"))
        if kind == "1" and score >= MIN_Q_SCORE and not a.get("ClosedDate"):
            qs[int(a["Id"])] = {"title": a.get("Title", ""), "body": a.get("Body", ""), "score": score,
                                "accepted": int(a.get("AcceptedAnswerId", "0") or 0)}
        elif kind == "2" and score >= MIN_A_SCORE:
            answers.setdefault(int(a["ParentId"]), []).append((int(a["Id"]), score, a.get("Body", "")))
        el.clear()
    stats = {"questions": len(qs), "kept": 0, "no_good_answer": 0, "image": 0, "length": 0, "links": 0, "style": 0}
    cands = []
    for qid, q in qs.items():
        ans = sorted(answers.get(qid, []), key=lambda x: -x[1])
        pick = next((x for x in ans if x[0] == q["accepted"]), None)
        if pick is None and ans and ans[0][1] >= MIN_TOP_SCORE:
            pick = ans[0]
        if pick is None:
            stats["no_good_answer"] += 1
            continue
        if "<img" in q["body"] or "<img" in pick[2]:
            stats["image"] += 1
            continue
        body = to_text(q["body"])
        question = normalize(f"{q['title'].strip()}\n\n{body}" if body else q["title"])
        answer = to_text(pick[2])
        if not (Q_CHARS[0] <= len(question) <= Q_CHARS[1] and A_CHARS[0] <= len(answer) <= A_CHARS[1]):
            stats["length"] += 1
            continue
        if answer.count("http") > 3 or len(re.sub(r"https?://\S+", "", answer)) < A_CHARS[0]:
            stats["links"] += 1
            continue
        if BAD_ANSWER.search(answer):
            stats["style"] += 1
            continue
        cands.append((pick[1] + q["score"], qid, question, answer, pick[0] == q["accepted"]))
    cands.sort(key=lambda c: -c[0])
    rows = [{"source": "stackexchange", "category": site.split(".")[0], "url": f"https://{site}/q/{qid}",
             "accepted": acc, "messages": [{"role": "user", "content": qn}, {"role": "assistant", "content": an}]}
            for _, qid, qn, an, acc in cands[:per_site]]
    stats["kept"] = len(rows)
    shutil.rmtree(xdir, ignore_errors=True)
    arc.unlink(missing_ok=True)
    return rows, stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "data" / "v7" / "sft_se"))
    ap.add_argument("--scratch", default="/tmp/se_sft")
    ap.add_argument("--per-site", type=int, default=PER_SITE)
    ap.add_argument("--sites", default=",".join(SITES))
    a = ap.parse_args()
    out, scratch = Path(a.out), Path(a.scratch)
    out.mkdir(parents=True, exist_ok=True)
    files = {s: (out / f"{s}.jsonl").open("w", encoding="utf-8", newline="\n") for s in ("train", "validation")}
    manifest = {"license": "CC BY-SA 4.0 (Stack Exchange; each record keeps its question URL for attribution)",
                "origin": "archive.org/details/stackexchange", "filters": {
                    "min_question_score": MIN_Q_SCORE, "min_accepted_score": MIN_A_SCORE,
                    "min_top_score_if_no_accepted": MIN_TOP_SCORE, "question_chars": Q_CHARS,
                    "answer_chars": A_CHARS, "per_site": a.per_site, "closed": "dropped", "images": "dropped"},
                "validation_per_mille": VAL_PER_MILLE, "sites": {}}
    try:
        for site in [s for s in a.sites.split(",") if s]:
            t0 = time.time()
            try:
                rows, stats = site_pairs(site, scratch, a.per_site)
            except Exception as exc:  # one bad dump must not lose the others
                print(f"{site}: FAILED {exc}", flush=True)
                manifest["sites"][site] = {"error": str(exc)}
                continue
            split_n = {"train": 0, "validation": 0}
            for r in rows:
                qid = r["url"].rsplit("/", 1)[1]
                split = "validation" if int(hashlib.sha256(f"{site}/{qid}".encode()).hexdigest()[:8], 16) % 1000 < VAL_PER_MILLE else "train"
                files[split].write(json.dumps(r, ensure_ascii=False) + "\n")
                split_n[split] += 1
            manifest["sites"][site] = {**stats, **split_n}
            print(f"{site}: {stats['kept']:,} pairs (train {split_n['train']:,} / val {split_n['validation']:,}) "
                  f"from {stats['questions']:,} questions | {stats} | {time.time() - t0:.0f}s", flush=True)
    finally:
        for f in files.values():
            f.close()
    (out / "manifest_sft_se.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    total = sum(v.get("kept", 0) for v in manifest["sites"].values())
    print(f"DONE: {total:,} pairs -> {out}", flush=True)
    return 0 if total else 1


if __name__ == "__main__":
    sys.exit(main())
