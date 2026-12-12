"""
ZYRNEXA V4 - instruction-tuning (SFT) data preparation.

Sources (both written by humans, no AI-generated answers):
  * databricks-dolly-15k  - CC BY-SA 3.0 - 15k instruction/answer pairs by Databricks staff
  * OpenAssistant oasst1  - Apache 2.0   - volunteer-written conversation trees;
    we keep English, non-deleted, non-synthetic messages and follow the
    best-ranked assistant reply at every step (one conversation per tree).

Output:
  data/v4/sft/train.jsonl, validation.jsonl   {"source", "messages":[{"role","content"}]}
  data/v4/sft/manifest_sft.json                licenses, SHA-256 of downloads, counts
Validation = 3% chosen by hash of the conversation text (deterministic).

Usage: .venv\\Scripts\\python.exe training\\v4\\prepare_sft_v4.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_corpus_v4 import download, normalize, sha256_file  # noqa: E402

OUT = PROJECT_ROOT / "data" / "v4" / "sft"
DOLLY_URL = ("https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/"
             "databricks-dolly-15k.jsonl")
OASST_URL = ("https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/main/data/"
             "train-00000-of-00001-b42a775f407cee45.parquet")
VAL_PER_MILLE = 30


def dolly(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            question = r["instruction"].strip()
            if r.get("context", "").strip():
                question += "\n\n" + r["context"].strip()
            yield {"source": "dolly", "category": r["category"],
                   "messages": [{"role": "user", "content": question},
                                {"role": "assistant", "content": r["response"]}]}


def oasst(path: Path):
    import pyarrow.parquet as pq
    rows = pq.read_table(path, columns=["message_id", "parent_id", "text", "role", "lang",
                                        "deleted", "synthetic", "rank", "review_result",
                                        "created_date"]).to_pylist()
    ok = {r["message_id"]: r for r in rows
          if r["lang"] == "en" and not r["deleted"] and not r["synthetic"]
          and r["review_result"] is not False}
    children = defaultdict(list)
    for r in ok.values():
        if r["parent_id"]:
            children[r["parent_id"]].append(r)

    def best_child(node):
        kids = children.get(node["message_id"], [])
        if not kids:
            return None
        if node["role"] == "prompter":  # pick best-ranked assistant reply (rank 0 = best)
            return min(kids, key=lambda k: (k["rank"] is None, k["rank"] or 0, str(k["created_date"])))
        return min(kids, key=lambda k: str(k["created_date"]))  # earliest follow-up question

    for root in (r for r in ok.values() if r["parent_id"] is None and r["role"] == "prompter"):
        messages, node = [], root
        while node is not None:
            role = "user" if node["role"] == "prompter" else "assistant"
            messages.append({"role": role, "content": node["text"]})
            node = best_child(node)
        if len(messages) % 2:
            messages.pop()  # must end with an assistant reply
        if messages:
            yield {"source": "oasst1", "category": "conversation", "messages": messages}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    dolly_path = download(DOLLY_URL, "databricks-dolly-15k.jsonl")
    oasst_path = download(OASST_URL, "oasst1_train.parquet")

    seen, counts = set(), defaultdict(lambda: {"train": 0, "validation": 0})
    files = {s: (OUT / f"{s}.jsonl").open("w", encoding="utf-8", newline="\n")
             for s in ("train", "validation")}
    skipped = 0
    try:
        for ex in list(dolly(dolly_path)) + list(oasst(oasst_path)):
            for m in ex["messages"]:
                m["content"] = normalize(m["content"])
            if any(not m["content"] for m in ex["messages"]):
                skipped += 1
                continue
            key = hashlib.sha256(json.dumps(ex["messages"], ensure_ascii=False).encode()).hexdigest()
            if key in seen:
                skipped += 1
                continue
            seen.add(key)
            split = "validation" if int(key[:8], 16) % 1000 < VAL_PER_MILLE else "train"
            files[split].write(json.dumps(ex, ensure_ascii=False) + "\n")
            counts[ex["source"]][split] += 1
    finally:
        for f in files.values():
            f.close()

    manifest = {
        "sources": {
            "dolly": {"url": DOLLY_URL, "license": "CC BY-SA 3.0", "sha256": sha256_file(dolly_path),
                      **counts["dolly"]},
            "oasst1": {"url": OASST_URL, "license": "Apache 2.0", "sha256": sha256_file(oasst_path),
                       "filter": "lang=en, not deleted, not synthetic, review ok, best-ranked path",
                       **counts["oasst1"]},
        },
        "skipped_empty_or_duplicate": skipped,
        "validation_per_mille": VAL_PER_MILLE,
    }
    (OUT / "manifest_sft.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for src, c in counts.items():
        print(f"{src:<8} train {c['train']:>6,} | validation {c['validation']:>4,}")
    print(f"skipped {skipped} | output {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
