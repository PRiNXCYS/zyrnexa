"""Build kaggle/ph_compare: score public translators / SEA LLMs on the SAME held-out PH Bible picks as eval_ph.py
(seed 0, 40 per language+direction, same chrF). Run: python tools/build_kaggle_ph_compare.py"""
import base64, gzip, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
test = (ROOT / "data/ph/eval/bible_test.jsonl").read_bytes()
src = (ROOT / "training/ph/eval_ph.py").read_text(encoding="utf-8")
chrf_src = src[src.index("def _ngrams"):src.index("def prompt")]
blob = base64.b64encode(gzip.compress(test)).decode()
body = r'''
import base64, gzip, json, random, time, traceback, os
from collections import Counter, defaultdict
import torch
T0 = time.time(); BUDGET_S = float(os.environ.get("ZX_BUDGET_H", "1.25")) * 3600
rows = [json.loads(l) for l in gzip.decompress(base64.b64decode(BLOB)).decode("utf-8").splitlines() if l.strip()]
by_lang = defaultdict(list)
for r in rows:
    by_lang[r["lang"]].append(r)
rng = random.Random(0)
PICKS = {lang: rng.sample(rs, min(40, len(rs))) for lang, rs in sorted(by_lang.items())}
NAMES = {"abc": "Ambala Ayta (Sambal)", "ceb": "Cebuano", "hil": "Hiligaynon", "ilo": "Ilocano",
         "klg": "Tagakaulo Kalagan", "tgl": "Tagalog", "eng": "English"}
NLLB = {"ceb": "ceb_Latn", "hil": "hil_Latn", "ilo": "ilo_Latn", "tgl": "tgl_Latn", "eng": "eng_Latn",
        "abc": None, "klg": None}
RESULTS = {}
def save():
    json.dump(RESULTS, open("/kaggle/working/ph_compare.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

def tasks():
    for lang, pick in PICKS.items():
        for d in ("to_eng", "from_eng"):
            srcs = [r["src"] if d == "to_eng" else r["en"] for r in pick]
            refs = [r["en"] if d == "to_eng" else r["src"] for r in pick]
            sl, tl = (lang, "eng") if d == "to_eng" else ("eng", lang)
            yield lang, d, sl, tl, srcs, refs

def run_nllb(mid):
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    tok = AutoTokenizer.from_pretrained(mid)
    m = AutoModelForSeq2SeqLM.from_pretrained(mid, torch_dtype=torch.float16).cuda().eval()
    vocab = tok.get_vocab()
    out = {}
    for lang, d, sl, tl, srcs, refs in tasks():
        s, t = NLLB[sl], NLLB[tl]
        if not s or not t or s not in vocab or t not in vocab:
            out[f"{lang}_{d}_chrf"] = None; continue
        tok.src_lang = s
        hyps = []
        for i in range(0, len(srcs), 20):
            enc = tok(srcs[i:i + 20], return_tensors="pt", padding=True, truncation=True, max_length=400).to("cuda")
            with torch.no_grad():
                g = m.generate(**enc, forced_bos_token_id=tok.convert_tokens_to_ids(t), max_new_tokens=256, num_beams=1)
            hyps += tok.batch_decode(g, skip_special_tokens=True)
        out[f"{lang}_{d}_chrf"] = chrf(hyps, refs)
        out.setdefault("samples", []).append({"lang": lang, "dir": d, "hyp": hyps[0], "ref": refs[0]})
        print(mid, lang, d, out[f"{lang}_{d}_chrf"], flush=True)
    del m; torch.cuda.empty_cache()
    return out

def clean(t):
    t = t.strip()
    lines = [l for l in t.splitlines() if l.strip()]
    if len(lines) > 1 and lines[0].rstrip().endswith(":"):
        lines = lines[1:]
    return (lines[0] if lines else "").strip().strip('"')

def run_llm(mid):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(mid); tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.float16, device_map="auto").eval()
    out = {}
    for lang, d, sl, tl, srcs, refs in tasks():
        if time.time() - T0 > BUDGET_S:
            out["stopped_early"] = True; break
        prompts = [tok.apply_chat_template([{"role": "user", "content":
                   f"Translate the following {NAMES[sl]} text into {NAMES[tl]}. Reply with the translation only.\n\n{x}"}],
                   tokenize=False, add_generation_prompt=True) for x in srcs]
        hyps = []
        for i in range(0, len(prompts), 20):
            enc = tok(prompts[i:i + 20], return_tensors="pt", padding=True, add_special_tokens=False).to(m.device)
            with torch.no_grad():
                g = m.generate(**enc, max_new_tokens=220, do_sample=False, pad_token_id=tok.pad_token_id)
            hyps += [clean(x) for x in tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]
        out[f"{lang}_{d}_chrf"] = chrf(hyps, refs)
        out.setdefault("samples", []).append({"lang": lang, "dir": d, "hyp": hyps[0], "ref": refs[0]})
        print(mid, lang, d, out[f"{lang}_{d}_chrf"], flush=True)
    del m; torch.cuda.empty_cache()
    return out

MODELS = [("facebook/nllb-200-distilled-600M", run_nllb), ("facebook/nllb-200-distilled-1.3B", run_nllb),
          ("aisingapore/Llama-SEA-LION-v3-8B-IT", run_llm), ("sail/Sailor2-8B-Chat", run_llm),
          ("facebook/nllb-200-3.3B", run_nllb)]
print("picks:", {k: len(v) for k, v in PICKS.items()}, flush=True)
for mid, fn in MODELS:
    if time.time() - T0 > BUDGET_S:
        RESULTS[mid] = {"skipped": "time budget"}; save(); continue
    t = time.time()
    try:
        RESULTS[mid] = fn(mid)
    except Exception as e:
        traceback.print_exc(); RESULTS[mid] = {"error": repr(e)[:300]}
    RESULTS[mid]["minutes"] = round((time.time() - t) / 60, 1)
    save()
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "samples"} for k, v in RESULTS.items()}), flush=True)
'''
out = ROOT / "kaggle/ph_compare"
out.mkdir(parents=True, exist_ok=True)
(out / "run_ph_compare.py").write_text(f'"""ZYRNEXA PH compare - GENERATED by tools/build_kaggle_ph_compare.py. Do not edit."""\n'
    f"BLOB = {blob!r}\nfrom collections import Counter\n{chrf_src}\n{body}", encoding="utf-8")
(out / "kernel-metadata.json").write_text(json.dumps({
    "id": "princeajcuyos/zyrnexa-ph-compare", "title": "zyrnexa-ph-compare", "code_file": "run_ph_compare.py",
    "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False,
    "enable_internet": True, "machine_shape": "NvidiaTeslaT4", "dataset_sources": [], "kernel_sources": [],
    "competition_sources": [], "model_sources": []}, indent=2), encoding="utf-8")
print("built", out, len(blob))
