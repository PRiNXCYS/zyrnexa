"""Evaluate the PH translator on the held-out Bible books (data/ph/eval/bible_test.jsonl, never trained on):
chrF per language and direction, plus how often the model keeps code placeholders itself (restore() guarantees
code comes back either way). Run: python training/ph/eval_ph.py --ckpt latest.pt --tokenizer tok.json --test bible_test.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
for sub in ("model/v8", "tokenizer/v8"):
    sys.path.insert(0, str(ROOT / sub))
import codespan  # noqa: E402

END_ID = 10  # <|end|>


def _ngrams(s: str, n: int) -> Counter:
    s = s.replace(" ", "")
    return Counter(s[i:i + n] for i in range(len(s) - n + 1))


def chrf(hyps: list[str], refs: list[str], n_max: int = 6, beta: float = 2.0) -> float:
    """Corpus chrF (character n-grams 1..6, recall weighted by beta=2), 0..100."""
    ps, rs = [], []
    for n in range(1, n_max + 1):
        match = hyp_total = ref_total = 0
        for h, r in zip(hyps, refs):
            hn, rn = _ngrams(h, n), _ngrams(r, n)
            match += sum((hn & rn).values())
            hyp_total += sum(hn.values())
            ref_total += sum(rn.values())
        if ref_total == 0:
            continue
        ps.append(match / hyp_total if hyp_total else 0.0)
        rs.append(match / ref_total)
    p, r = sum(ps) / len(ps), sum(rs) / len(rs)
    if p + r == 0:
        return 0.0
    return round(100 * (1 + beta ** 2) * p * r / (beta ** 2 * p + r), 4)


def prompt(src_lang: str, tgt_lang: str, text: str) -> str:
    return f"<|user|>[{src_lang}->{tgt_lang}]\n{text}<|assistant|>"


@torch.no_grad()
def translate(model, tok, src_lang: str, tgt_lang: str, text: str, max_new: int = 256, device: str = "cuda",
              raw: bool = False) -> str:
    masked, spans = codespan.protect(text)
    ids = torch.tensor([tok.encode_with_special(prompt(src_lang, tgt_lang, masked))], device=device)
    out = model.generate(ids, max_new_tokens=max_new, temperature=0, eos_id=END_ID)[0, ids.size(1):].tolist()
    if END_ID in out:
        out = out[:out.index(END_ID)]
    text_out = tok.decode(out).strip()
    return text_out if raw else codespan.restore(text_out, spans)


def main() -> int:
    from model_v8 import ZyrnexaConfigV8, ZyrnexaModelV8  # noqa: PLC0415
    from tokenizer_v8 import ZyrnexaTokenizerV8  # noqa: PLC0415
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--per", type=int, default=40, help="examples per language and direction")
    ap.add_argument("--out", default="eval_ph.json")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    st = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    model = ZyrnexaModelV8(ZyrnexaConfigV8(**st["config"]))
    model.load_state_dict(st["model"])
    model.to(dev).eval()
    if dev == "cuda":
        model.half()
    tok = ZyrnexaTokenizerV8.load(Path(a.tokenizer))
    rows = [json.loads(l) for l in open(a.test, encoding="utf-8")]
    by_lang = defaultdict(list)
    for r in rows:
        by_lang[r["lang"]].append(r)
    rng = random.Random(0)
    report, samples = {"step": st.get("step")}, []
    kept = total = 0
    for lang, rs in sorted(by_lang.items()):
        pick = rng.sample(rs, min(a.per, len(rs)))
        for direction in ("to_eng", "from_eng"):
            hyps, refs = [], []
            for r in pick:
                src, ref = (r["src"], r["en"]) if direction == "to_eng" else (r["en"], r["src"])
                sl, tl = (lang, "eng") if direction == "to_eng" else ("eng", lang)
                hyps.append(translate(model, tok, sl, tl, src, device=dev))
                refs.append(ref)
            report[f"{lang}_{direction}_chrf"] = chrf(hyps, refs)
            samples.append({"lang": lang, "dir": direction, "src": src, "ref": ref, "hyp": hyps[-1]})
        for r in pick[:10]:  # placeholder copying, measured before restore()
            out = translate(model, tok, lang, "eng", r["src"] + " `npm run build`", device=dev, raw=True)
            kept += "\u27e60\u27e7" in out
            total += 1
        print(lang, {k: v for k, v in report.items() if k.startswith(lang)}, flush=True)
    report["placeholder_kept_rate"] = round(kept / max(total, 1), 3)
    report["samples"] = samples
    Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "samples"}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
