"""Back-translation, step 2 of 4: translate the pool (bt_pool.py) with the current checkpoint on one GPU.

For every pool row: greedy translation (FastDecoder) + its log-probability (forward score), then the REVERSE score:
log p(original text | the translation) in the opposite direction. bt_filter.py keeps pairs both directions agree on
(dual conditional cross-entropy, Junczys-Dowmunt 2018): a hallucinated translation explains the original badly.
Work is split into chunks (chunk k -> shard k % num_shards); each finished chunk is appended to --out (plain JSONL,
one flush per chunk), so a crash or a re-run resumes where it stopped and never writes a row twice.
Stops starting new chunks after --time-budget-h. Pool order is shuffled, so a cut-short run is still balanced.
Run: python training/ph/bt_run.py --ckpt latest.pt --tokenizer tok.json --pool bt_pool.jsonl.gz --out bt_out_0.jsonl
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
for sub in ("model/v8", "tokenizer/v8"):
    sys.path.insert(0, str(ROOT / sub))
import codespan  # noqa: E402


def open_text(path):
    """gzip or plain JSONL, decided by the first two bytes (Kaggle unpacks .gz files in datasets and renames them)."""
    with open(path, "rb") as f:
        magic = f.read(2)
    return gzip.open(path, "rt", encoding="utf-8") if magic == b"\x1f\x8b" else open(path, encoding="utf-8")
import eval_ph  # noqa: E402
from bt_decode import FastDecoder  # noqa: E402

MAX_NEW_CAP = 384


def max_new_for(n_src_text_tokens: int) -> int:
    return min(MAX_NEW_CAP, int(2.2 * n_src_text_tokens) + 16)


def done_ids(path: Path) -> set[str]:
    got = set()
    if path.exists():
        for line in open(path, encoding="utf-8"):
            try:
                got.add(json.loads(line)["id"])
            except (json.JSONDecodeError, KeyError):
                pass  # a line cut by a crash: that row is simply redone
    return got


def batches(lengths: list[int], extra: list[int], batch_tokens: int, max_batch: int):
    """Index lists, shortest first; each batch fits rows x (longest prompt + its new tokens) <= batch_tokens."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    i = 0
    while i < len(order):
        j, worst = i, 0
        while j < len(order) and j - i < max_batch:
            worst2 = max(worst, lengths[order[j]] + extra[order[j]])
            if (j - i + 1) * worst2 > batch_tokens and j > i:
                break
            worst, j = worst2, j + 1
        yield order[i:j]
        i = j


def run_split(fn, idx: list[int]):
    """fn(idx) -> list; on CUDA out-of-memory split the batch in two and retry (down to one row)."""
    try:
        return fn(idx)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        if len(idx) == 1:
            raise
        h = len(idx) // 2
        return run_split(fn, idx[:h]) + run_split(fn, idx[h:])


def process_chunk(dec: FastDecoder, tok, rows: list[dict], batch_tokens: int, max_batch: int) -> tuple[list[dict], int]:
    header = [tok.encode_with_special(eval_ph.prompt(r["src_lang"], r["tgt_lang"], "")) for r in rows]
    prompts = [tok.encode_with_special(eval_ph.prompt(r["src_lang"], r["tgt_lang"], r["text"])) for r in rows]
    limits = [max_new_for(len(p) - len(h)) for p, h in zip(prompts, header)]
    gen: list[dict | None] = [None] * len(rows)

    def do_gen(idx):
        return dec.generate([prompts[k] for k in idx], [limits[k] for k in idx], eval_ph.END_ID)
    for idx in batches([len(p) for p in prompts], limits, batch_tokens, max_batch):
        for k, g in zip(idx, run_split(do_gen, idx)):
            gen[k] = g
    new_tokens = sum(g["n"] for g in gen)  # type: ignore[union-attr]
    out = []
    rev_p, rev_a, rev_k = [], [], []
    for k, (r, g) in enumerate(zip(rows, gen)):
        hyp = tok.decode(g["tokens"]).strip()
        o = {"id": r["id"], "dir": r["dir"], "src_lang": r["src_lang"], "tgt_lang": r["tgt_lang"], "text": r["text"],
             "hyp": hyp, "fin": g["finished"], "f_lp": round(g["logprob"], 4), "f_n": g["n"], "b_lp": None, "b_n": 0}
        out.append(o)
        if g["finished"] and hyp:
            rev_p.append(tok.encode_with_special(eval_ph.prompt(r["tgt_lang"], r["src_lang"], hyp)))
            rev_a.append(tok.encode_with_special(r["text"]) + [eval_ph.END_ID])
            rev_k.append(k)

    def do_score(idx):
        return dec.score([rev_p[k] for k in idx], [rev_a[k] for k in idx])
    if rev_k:
        for idx in batches([len(p) + len(a) for p, a in zip(rev_p, rev_a)], [0] * len(rev_p), batch_tokens, max_batch * 2):
            for k, s in zip(idx, run_split(do_score, idx)):
                out[rev_k[k]]["b_lp"], out[rev_k[k]]["b_n"] = round(s["logprob"], 4), s["n"]
    return out, new_tokens


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--batch-tokens", type=int, default=48000)
    ap.add_argument("--max-batch", type=int, default=192)
    ap.add_argument("--time-budget-h", type=float, default=3.0)
    ap.add_argument("--limit", type=int, default=0, help="only the first N pool rows (tests)")
    ap.add_argument("--require-gpu", action="store_true", help="exit 4 instead of running on the CPU")
    a = ap.parse_args()
    t0 = time.time()
    from eval_fast import load  # noqa: PLC0415
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.require_gpu and dev != "cuda":
        print(json.dumps({"event": "error", "error": "no GPU visible (--require-gpu)"}), flush=True)
        return 4
    model, tok, step = load(a.ckpt, a.tokenizer, dev)
    dec = FastDecoder(model)
    with open_text(a.pool) as f:
        rows = [json.loads(l) for l in f]
    if a.limit:
        rows = rows[:a.limit]
    bad = [r["id"] for r in rows if codespan.protect(r["text"])[1]]
    if bad:
        raise SystemExit(f"pool rows with code spans (bt_pool should have dropped them): {bad[:5]}")
    out_path = Path(a.out)
    have = done_ids(out_path)
    chunks = [rows[i:i + a.chunk] for i in range(0, len(rows), a.chunk)]
    mine = [c for k, c in enumerate(chunks) if k % a.num_shards == a.shard]
    todo = sum(len(c) for c in mine)
    print(json.dumps({"event": "start", "step": step, "device": dev, "rows_in_shard": todo, "already_done": len(have),
                      "chunks": len(mine)}), flush=True)
    done = gen_tok = 0
    with open(out_path, "a", encoding="utf-8") as fo:
        for ci, c in enumerate(mine):
            if time.time() - t0 > a.time_budget_h * 3600:
                print(json.dumps({"event": "time_budget", "chunk": ci}), flush=True)
                break
            c = [r for r in c if r["id"] not in have]
            if not c:
                continue
            t1 = time.time()
            res, nt = process_chunk(dec, tok, c, a.batch_tokens, a.max_batch)
            for o in res:
                fo.write(json.dumps(o, ensure_ascii=False) + "\n")
            fo.flush()
            done += len(res)
            gen_tok += nt
            dt = time.time() - t1
            print(json.dumps({"event": "chunk", "i": ci, "rows": len(res), "done": done, "of": todo,
                              "finished": round(sum(o["fin"] for o in res) / len(res), 3),
                              "gen_tok_s": round(nt / dt, 1), "rows_s": round(len(res) / dt, 2),
                              "hours": round((time.time() - t0) / 3600, 3)}), flush=True)
    print(json.dumps({"event": "done", "rows": done, "gen_tokens": gen_tok, "hours": round((time.time() - t0) / 3600, 3)}),
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
