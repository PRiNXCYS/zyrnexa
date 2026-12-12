"""
ZYRNEXA V7 - chat (SFT) data, prepared before V7 finishes pretraining.

Human-written only (same rule as V4):
  * databricks-dolly-15k  - CC BY-SA 3.0 - instruction/answer pairs written by Databricks staff
  * OpenAssistant oasst2  - Apache 2.0   - volunteer-written conversation trees (superset of oasst1)
    Filter: English, not deleted, not synthetic, review not failed.
    Upgrade over V4: at each user turn keep the best AND second-best human-ranked replies (rank 0 and 1),
    so one tree gives up to MAX_PATHS conversations instead of one.
Train/validation split is by conversation TREE (hash of the root id), so branches of one conversation never
leak across the split. Output is tokenizer-independent: data/v7/sft/{train,validation}.jsonl + manifest_sft.json

Usage: .venv\\Scripts\\python.exe training\\v7\\prepare_sft_v7.py
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training" / "v4"))
from fetch_corpus_v4 import download, normalize, sha256_file  # noqa: E402
from prepare_sft_v4 import DOLLY_URL, dolly  # noqa: E402

OUT = ROOT / "data" / "v7" / "sft"
OASST2 = {"train": "https://huggingface.co/datasets/OpenAssistant/oasst2/resolve/main/data/train-00000-of-00001-88ba0162028a73fc.parquet",
          "validation": "https://huggingface.co/datasets/OpenAssistant/oasst2/resolve/main/data/validation-00000-of-00001-1deeef95c3248fe0.parquet"}
VAL_PER_MILLE = 30
# replies that give the model ANOTHER assistant's identity (it must not learn to call itself Open Assistant / ChatGPT)
FOREIGN_ID = re.compile(r"open[\s-]?assistant|laion|chatgpt|openai", re.I)
MAX_PATHS = 4          # conversations kept per tree
KEEP_RANKS = (0, 1)    # human ranking of sibling assistant replies, 0 = best


def oasst2(paths: list[Path]):
    import pyarrow.parquet as pq
    rows = []
    for p in paths:
        rows += pq.read_table(p, columns=["message_id", "parent_id", "message_tree_id", "text", "role", "lang",
                                          "deleted", "synthetic", "rank", "review_result", "created_date"]).to_pylist()
    ok = {r["message_id"]: r for r in rows
          if r["lang"] == "en" and not r["deleted"] and not r["synthetic"] and r["review_result"] is not False}
    kids = defaultdict(list)
    for r in ok.values():
        if r["parent_id"] in ok:
            kids[r["parent_id"]].append(r)

    def replies(node):
        ch = kids.get(node["message_id"], [])
        if node["role"] == "prompter":   # assistant replies: best two by human rank (unranked -> earliest only)
            ranked = sorted((c for c in ch if c["rank"] is not None), key=lambda c: c["rank"])
            keep = [c for c in ranked if c["rank"] in KEEP_RANKS]
            return keep or sorted(ch, key=lambda c: str(c["created_date"]))[:1]
        return sorted(ch, key=lambda c: str(c["created_date"]))[:1]   # one follow-up question per reply

    def walk(node, msgs):
        msgs = msgs + [{"role": "user" if node["role"] == "prompter" else "assistant", "content": node["text"]}]
        nxt = replies(node)
        if not nxt:
            yield msgs
            return
        for c in nxt:
            yield from walk(c, msgs)

    for root in (r for r in ok.values() if r["parent_id"] is None and r["role"] == "prompter"):
        n = 0
        for msgs in walk(root, []):
            if len(msgs) % 2:
                msgs = msgs[:-1]   # must end with an assistant reply
            if msgs:
                yield {"source": "oasst2", "category": "conversation", "tree": root["message_tree_id"], "messages": msgs}
                n += 1
                if n >= MAX_PATHS:
                    break


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    dolly_path = download(DOLLY_URL, "databricks-dolly-15k.jsonl")
    o_paths = [download(u, f"oasst2_{s}.parquet") for s, u in OASST2.items()]
    seen, skipped = set(), 0
    counts = defaultdict(lambda: {"train": 0, "validation": 0, "turns": 0})
    files = {s: (OUT / f"{s}.jsonl").open("w", encoding="utf-8", newline="\n") for s in ("train", "validation")}
    try:
        for ex in list(dolly(dolly_path)) + list(oasst2(o_paths)):
            for m in ex["messages"]:
                m["content"] = normalize(m["content"])
            if any(not m["content"] for m in ex["messages"]):
                skipped += 1
                continue
            if any(m["role"] == "assistant" and FOREIGN_ID.search(m["content"]) for m in ex["messages"]):
                counts[ex["source"]]["dropped_foreign_identity"] = counts[ex["source"]].get("dropped_foreign_identity", 0) + 1
                continue
            key = hashlib.sha256(json.dumps(ex["messages"], ensure_ascii=False).encode()).hexdigest()
            if key in seen:
                skipped += 1
                continue
            seen.add(key)
            ex.pop("tree", None)
            group = ex["messages"][0]["content"].strip().lower()   # split by first message: same prompt never on both sides
            split = "validation" if int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 1000 < VAL_PER_MILLE else "train"
            files[split].write(json.dumps(ex, ensure_ascii=False) + "\n")
            counts[ex["source"]][split] += 1
            counts[ex["source"]]["turns"] += len(ex["messages"]) // 2
    finally:
        for f in files.values():
            f.close()
    manifest = {"sources": {
        "dolly": {"url": DOLLY_URL, "license": "CC BY-SA 3.0", "sha256": sha256_file(dolly_path), **counts["dolly"]},
        "oasst2": {"urls": OASST2, "license": "Apache 2.0", "sha256": [sha256_file(p) for p in o_paths],
                   "filter": f"lang=en, not deleted, not synthetic, review ok, assistant ranks {KEEP_RANKS}, <= {MAX_PATHS} paths/tree",
                   **counts["oasst2"]}},
        "skipped_empty_or_duplicate": skipped, "validation_per_mille": VAL_PER_MILLE, "split": "by first user message", "identity_filter": FOREIGN_ID.pattern}
    (OUT / "manifest_sft.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for src, c in counts.items():
        print(f"{src:<7} train {c['train']:>6,} | validation {c['validation']:>4,} | assistant turns {c['turns']:,}")
    print(f"skipped {skipped} | output {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
