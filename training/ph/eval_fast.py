"""Fast PH translator evaluation with bt_decode.FastDecoder (batched, KV cache), same prompts, code-span handling
and chrF as eval_ph.py.

  --mode picks   eval_ph.py's own picks (40 per language, random.Random(0)); with --ref eval_ph.json it is a GATE
                 (proves the fast decoder matches the slow one before any long GPU job relies on it):
                 1. exact: in fp32, --exact sentences translated by eval_ph.translate and by the fast decoder must
                    be identical (>= 90%; fp32 near-ties are ~never)
                 2. scores: in fp16 (as eval_ph.py ran), the 12 chrF numbers vs eval_ph.json: mean |diff| <= --tol
                    and every |diff| <= --max-diff (fp16 rounding flips a few near-tie tokens, and abc has only 14
                    sentences, so one changed sentence can move its score by a point or two)
  --mode full    every held-out sentence, both directions (abc has 14, klg 29: 40-pick scores on those are noise);
                 saves per-sentence hypotheses so two checkpoints can be compared sentence by sentence
Run: python training/ph/eval_fast.py --ckpt latest.pt --tokenizer tok.json --test bible_test.jsonl --mode full --out f.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
for sub in ("model/v8", "tokenizer/v8"):
    sys.path.insert(0, str(ROOT / sub))
import codespan  # noqa: E402
import eval_ph  # noqa: E402
from bt_decode import FastDecoder  # noqa: E402

MAX_NEW = 256  # eval_ph.translate default


def eval_ph_picks(rows: list[dict], per: int = 40) -> dict[str, list[dict]]:
    """Exactly the rows eval_ph.main() evaluates (same grouping, sort order and rng)."""
    by_lang = defaultdict(list)
    for r in rows:
        by_lang[r["lang"]].append(r)
    rng = random.Random(0)
    return {lang: rng.sample(rs, min(per, len(rs))) for lang, rs in sorted(by_lang.items())}


def all_rows(rows: list[dict]) -> dict[str, list[dict]]:
    by_lang = defaultdict(list)
    for r in rows:
        by_lang[r["lang"]].append(r)
    return dict(sorted(by_lang.items()))


def translate_many(dec: FastDecoder, tok, items: list[tuple[str, str, str]], batch_tokens: int = 60000,
                   max_batch: int = 64, max_new: int = MAX_NEW) -> list[str]:
    """items = (src_lang, tgt_lang, text). Same as eval_ph.translate (protect -> prompt -> greedy -> restore)."""
    prompts, spans = [], []
    for sl, tl, text in items:
        masked, sp = codespan.protect(text)
        prompts.append(tok.encode_with_special(eval_ph.prompt(sl, tl, masked)))
        spans.append(sp)
    order = sorted(range(len(items)), key=lambda i: len(prompts[i]))
    outs: list[str | None] = [None] * len(items)
    i = 0
    while i < len(order):
        j = i
        while j < len(order) and j - i < max_batch and (j - i + 1) * (len(prompts[order[j]]) + max_new) <= batch_tokens:
            j += 1
        j = max(j, i + 1)
        idx = order[i:j]
        res = dec.generate([prompts[k] for k in idx], max_new, eval_ph.END_ID)
        for k, r in zip(idx, res):
            outs[k] = codespan.restore(tok.decode(r["tokens"]).strip(), spans[k])
        i = j
    return outs  # type: ignore[return-value]


def evaluate(dec: FastDecoder, tok, groups: dict[str, list[dict]], **kw) -> tuple[dict, list[dict]]:
    report, sents = {}, []
    items, keys = [], []
    for lang, rs in groups.items():
        for direction in ("to_eng", "from_eng"):
            for r in rs:
                src, ref = (r["src"], r["en"]) if direction == "to_eng" else (r["en"], r["src"])
                sl, tl = (lang, "eng") if direction == "to_eng" else ("eng", lang)
                items.append((sl, tl, src))
                keys.append((lang, direction, src, ref, r.get("ref")))
    t0 = time.time()
    hyps = translate_many(dec, tok, items, **kw)
    secs = time.time() - t0
    by = defaultdict(lambda: ([], []))
    for (lang, direction, src, ref, vref), h in zip(keys, hyps):
        by[(lang, direction)][0].append(h)
        by[(lang, direction)][1].append(ref)
        sents.append({"lang": lang, "dir": direction, "verse": vref, "src": src, "ref": ref, "hyp": h})
    for (lang, direction), (hs, rs) in sorted(by.items()):
        report[f"{lang}_{direction}_chrf"] = eval_ph.chrf(hs, rs)
        report[f"{lang}_{direction}_n"] = len(hs)
    report["translations"], report["seconds"] = len(items), round(secs, 1)
    return report, sents


def load(ckpt: str, tok_path: str, dev: str):
    from model_v8 import ZyrnexaConfigV8, ZyrnexaModelV8  # noqa: PLC0415
    from tokenizer_v8 import ZyrnexaTokenizerV8  # noqa: PLC0415
    st = torch.load(ckpt, map_location="cpu", weights_only=True, mmap=True)  # mmap: the optimizer state is never read
    model = ZyrnexaModelV8(ZyrnexaConfigV8(**st["config"]))
    model.load_state_dict(st["model"])
    model.to(dev).eval()
    if dev == "cuda":
        model.half()  # as eval_ph.py
    return model, ZyrnexaTokenizerV8.load(Path(tok_path)), st.get("step")


def gate(report: dict, ref: dict, tol: float, max_diff: float) -> tuple[bool, dict]:
    diffs = {}
    for k, v in ref.items():
        if k.endswith("_chrf"):
            diffs[k] = round(report[k] - v, 3)
    if len(diffs) != 12:
        return False, diffs
    mean_abs = sum(abs(d) for d in diffs.values()) / len(diffs)
    return mean_abs <= tol and all(abs(d) <= max_diff for d in diffs.values()), diffs


def exact_check(model, tok, groups: dict[str, list[dict]], n: int, dev: str) -> tuple[float, list[dict]]:
    """fp32: eval_ph.translate (slow, one at a time) vs the fast decoder on the first n picked sentences
    (spread over languages and both directions). Returns the identical share and the mismatches."""
    model.float()
    items = []
    per = max(1, n // (2 * max(1, len(groups))))
    for lang, rs in groups.items():
        for r in rs[:per]:
            items.append((lang, "eng", r["src"]))
            items.append(("eng", lang, r["en"]))
    items = items[:n]
    slow = [eval_ph.translate(model, tok, sl, tl, x, max_new=MAX_NEW, device=dev) for sl, tl, x in items]
    fast = translate_many(FastDecoder(model), tok, items)
    bad = [{"src_lang": sl, "tgt_lang": tl, "src": x, "slow": a, "fast": b}
           for (sl, tl, x), a, b in zip(items, slow, fast) if a != b]
    return 1 - len(bad) / max(1, len(items)), bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--mode", choices=["picks", "full"], default="full")
    ap.add_argument("--ref", default="", help="eval_ph.json of the same checkpoint: turns --mode picks into a gate")
    ap.add_argument("--tol", type=float, default=0.75, help="gate: max mean |chrF diff| over the 12")
    ap.add_argument("--max-diff", type=float, default=3.0, help="gate: max |chrF diff| of any one")
    ap.add_argument("--exact", type=int, default=24, help="gate: sentences for the fp32 slow-vs-fast check")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-tokens", type=int, default=60000)
    ap.add_argument("--require-gpu", action="store_true", help="exit 4 instead of running on the CPU")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.require_gpu and dev != "cuda":
        print("no GPU visible (--require-gpu)", flush=True)
        return 4
    model, tok, step = load(a.ckpt, a.tokenizer, dev)
    rows = [json.loads(l) for l in open(a.test, encoding="utf-8")]
    groups = eval_ph_picks(rows) if a.mode == "picks" else all_rows(rows)
    exact = None
    if a.ref:
        exact = exact_check(model, tok, groups, a.exact, dev)
        print(json.dumps({"exact_share": exact[0], "mismatches": len(exact[1])}), flush=True)
        if dev == "cuda":
            model.half()  # the scores part runs as eval_ph.py did
    dec = FastDecoder(model)
    report, sents = evaluate(dec, tok, groups, batch_tokens=a.batch_tokens)
    report = {"step": step, "mode": a.mode, **report}
    ok = True
    if a.ref:
        ref = json.loads(Path(a.ref).read_text(encoding="utf-8"))
        if ref.get("step") != step:
            print(f"GATE: reference eval is for step {ref.get('step')}, checkpoint is step {step}", flush=True)
            ok = False
        good, diffs = gate(report, ref, a.tol, a.max_diff)
        ok = ok and good and exact[0] >= 0.9
        report["gate"] = {"ok": ok, "tol_mean_abs": a.tol, "max_diff": a.max_diff, "diff_vs_eval_ph": diffs,
                          "exact_share_fp32": round(exact[0], 3), "exact_mismatches": exact[1]}
    Path(a.out).write_text(json.dumps({"report": report, "sentences": sents}, ensure_ascii=False, indent=1),
                           encoding="utf-8")
    print(json.dumps(report), flush=True)
    return 0 if ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
