"""
End-to-end CPU test of train_v8_jax.py (8 virtual devices, tiny model, a synthetic dataset on disk):

  1. resumes a torch-format TPU checkpoint, trains, logs, evaluates, self-checks a save, saves at the end
  2. step 1 (float32) = the torch model's objective on the SAME batch from the SAME checkpoint (the data stream is
     the torch trainer's: StaticSampler seeded with seed + step)
  3. its checkpoint resumes in a second run (step, optimizer step, best carry on) and loads into the torch model
  4. --bench-steps + --gate-dump write the files the runner and tools/v8_gate.py read; the gate passes a run
     against itself and the dump of a torch reference built from the same batches

  set PYTHONPATH=<dir with jax>  &  python training/v8/tests_train_v8_jax.py
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from train_v8 import load_parts  # noqa: E402  (sys.path for model/tokenizer)
import fast_v8  # noqa: E402
from train_v8_tpu import StaticSampler  # noqa: E402
from model_v8 import PRESETS, ZyrnexaConfigV8, ZyrnexaModelV8  # noqa: E402
from tokenizer_v8 import ZyrnexaTokenizerV8  # noqa: E402

TOK = ROOT / "tokenizer" / "v8" / "tokenizer_v8_128k_g3.json"
RESULTS = []


def check(name, ok, info=""):
    RESULTS.append((name, bool(ok)))
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {info}", flush=True)


def make_data(root: Path, vocab: int, seed: int = 0):
    """3 sources (one code), train + validation, documents of random length; the real file layout."""
    g = np.random.default_rng(seed)
    part = root / "part0"
    man = {"dtype": "uint32", "sources": {}}
    for name, n_tok, code in (("web_a", 60000, False), ("code_py", 40000, True), ("sec_b", 30000, False)):
        entry = {"source": ("code_" if code else "") + name, "weight": 1.0}
        for split, n in (("train", n_tok), ("validation", 6000)):
            d = part / split
            d.mkdir(parents=True, exist_ok=True)
            toks = g.integers(10, vocab, n, dtype=np.uint32)
            starts = np.concatenate([[0], np.sort(g.choice(np.arange(1, n), n // 300, replace=False))]).astype(np.int64)
            toks.tofile(d / f"{name}.bin")
            np.save(d / f"{name}.idx.npy", starts)
            entry[split] = {"tokens": int(n)}
        man["sources"][name] = entry
    (part / "manifest_v8_part0.json").write_text(json.dumps(man))


def make_ckpt(path: Path, cfg: ZyrnexaConfigV8, step: int = 40, opt_t: int = 40):
    torch.manual_seed(1)
    m = ZyrnexaModelV8(cfg)
    with torch.no_grad():
        for a in m.mtp:
            a[1].weight.normal_(0, 0.02)
    sd = {k: v.detach().clone() for k, v in m.state_dict().items()}
    mom = {"m": {k: (1e-4 * torch.randn_like(v)).to(torch.bfloat16) for k, v in sd.items()},
           "v": {k: (1e-8 * torch.rand_like(v)).to(torch.bfloat16) for k, v in sd.items()}}
    torch.save({"model": sd, "moments": mom, "optimizer_name": "zx_adamw_spmd", "opt_t": opt_t, "opt_start": 0,
                "step": step, "tokens_seen": step * 1024, "best": 9.9, "best16": 9.9, "config": cfg.to_dict(),
                "tokenizer_vocab": cfg.vocab_size, "trainer": "test"}, path)
    return m


def run(args, env=None, timeout=1800):
    cmd = [sys.executable, "-u", str(HERE / "train_v8_jax.py")] + args
    r = subprocess.run(cmd, capture_output=True, text=True, env=env or os.environ, timeout=timeout)
    return r.returncode, r.stdout + r.stderr


def events(path: Path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def torch_step1(m, data_root: Path, cfg, ctx, batch, accum, draw, seed, step0, fim):
    """the torch objective of the JAX run's first step: same sampler, same draws, mean over draws, fp32"""
    train_src, weights = load_parts([data_root], "train")
    sampler = StaticSampler(train_src, weights, ctx, draw, seed + step0, fim)
    groups = batch // draw
    m.zero_grad()
    parts = {"ce": 0.0, "z": 0.0, "mtp": 0.0}
    n_draws = accum * groups
    for _ in range(accum):
        x, y, d = fast_v8.take(sampler, groups)
        for gi in range(groups):
            sl = slice(gi * draw, (gi + 1) * draw)
            _, loss = m(x[sl], y[sl], d[sl])
            (loss / n_draws).backward()
            for k in parts:
                parts[k] += float(m.last_losses[k]) / n_draws
    gsq = {n: float(p.grad.double().pow(2).sum()) for n, p in m.named_parameters()}
    gn = float(np.sqrt(sum(gsq.values())))
    return parts, gn, gsq


def main() -> int:
    t0 = time.time()
    tok = ZyrnexaTokenizerV8.load(TOK)
    cfg = ZyrnexaConfigV8(**{**PRESETS["tiny"].to_dict(), "vocab_size": tok.vocab_size, "context_length": 64})
    work = Path(tempfile.mkdtemp(prefix="zxjt_", dir=os.environ.get("ZX_TEST_TMP") or None))
    data = work / "data"
    make_data(data, tok.vocab_size)
    ck0 = work / "start" / "latest.pt"
    ck0.parent.mkdir(parents=True)
    tm = make_ckpt(ck0, cfg)
    common = ["--data-roots", str(data), "--tokenizer", str(TOK), "--preset", "tiny", "--ctx", "64", "--batch", "16",
              "--grad-accum", "2", "--draw", "8", "--val-windows", "8", "--warmup", "10", "--seed", "77",
              "--fim-rate", "0.5", "--attn", "xla", "--remat", "dots", "--loss-chunk", "16", "--prefetch", "2"]

    # 1) a short run from the torch checkpoint
    out1 = work / "run1"
    rc, txt = run(common + ["--out", str(out1), "--tmp-dir", str(work / "tmp1"), "--resume", str(ck0), "--max-steps", "46",
                            "--eval-every", "44", "--log-every", "1", "--selfcheck-step", "3", "--fp32"])
    ev = events(out1 / "train_log.jsonl") if (out1 / "train_log.jsonl").exists() else []
    kinds = [e.get("event", "step") for e in ev]
    check("run 1 finishes (exit 0)", rc == 0, f"exit {rc}" + ("" if rc == 0 else "\n" + txt[-3000:]))
    check("run 1 logs start/selfcheck/eval/saved/done", all(k in kinds for k in ("start", "selfcheck_ok", "eval", "saved", "done")),
          str(sorted(set(kinds))))
    steps = [e for e in ev if "event" not in e]
    check("run 1 trains steps 41..46", [e["step"] for e in steps] == list(range(41, 47)), str([e["step"] for e in steps]))

    # 2) step 1 = torch on the same batch
    parts_t, gn_t, gsq_t = torch_step1(tm, data, cfg, 64, 16, 2, 8, 77, 40, 0.5)
    s1 = steps[0] if steps else {}
    ok = steps and all(abs(s1[k] - parts_t[k]) <= 2e-5 * abs(parts_t[k]) + 1e-6 for k in parts_t)
    check("step 1 ce/z/mtp = torch (same checkpoint, same batch, fp32)", ok,
          f"jax {[s1.get(k) for k in parts_t]} torch {[round(parts_t[k], 4) for k in parts_t]}")
    check("step 1 gnorm = torch", steps and abs(s1["gnorm"] - gn_t) <= 2e-3 * gn_t + 1e-3,
          f"jax {s1.get('gnorm')} torch {gn_t:.4f}")

    # 3) resume its own checkpoint; torch loads it
    ck1 = out1 / "latest.pt"
    st = torch.load(ck1, map_location="cpu", weights_only=True) if ck1.exists() else {}
    check("checkpoint = torch trainer format", st.get("optimizer_name") == "zx_adamw_spmd" and st.get("step") == 46
          and st.get("opt_t") == 46 and st.get("config") == cfg.to_dict() and list(st.get("model", {})) == list(tm.state_dict()),
          f"step {st.get('step')} opt_t {st.get('opt_t')} trainer {st.get('trainer')}")
    m2 = ZyrnexaModelV8(cfg)
    res = m2.load_state_dict(st["model"], strict=True) if st else None
    check("torch model loads it (strict)", res is not None and not res.missing_keys and not res.unexpected_keys)
    out2 = work / "run2"
    rc, txt = run(common + ["--out", str(out2), "--tmp-dir", str(work / "tmp2"), "--resume", f"{ck1},{ck0}", "--max-steps", "49",
                            "--eval-every", "1000", "--log-every", "1", "--selfcheck-step", "0"])
    ev2 = events(out2 / "train_log.jsonl") if (out2 / "train_log.jsonl").exists() else []
    st2 = [e for e in ev2 if "event" not in e]
    start2 = next((e for e in ev2 if e.get("event") == "start"), {})
    check("run 2 resumes the newer checkpoint and continues", rc == 0 and start2.get("step") == 46
          and [e["step"] for e in st2] == [47, 48, 49], f"exit {rc} start {start2.get('step')} steps {[e['step'] for e in st2]}"
          + ("" if rc == 0 else "\n" + txt[-2000:]))

    # 4) bench + gate dump, and the gate tool
    gd, bj = work / "gate_a.json", work / "bench_a.json"
    rc, txt = run(common + ["--out", str(work / "gate_a"), "--resume", str(ck0), "--bench-steps", "3", "--bench-json", str(bj),
                            "--gate-dump", str(gd), "--fp32"])
    g = json.loads(gd.read_text()) if gd.exists() else {}
    b = json.loads(bj.read_text()) if bj.exists() else {}
    # (3 warm-up + 3 timed steps; like train_v8_tpu.py the last step returns before its record: 5 records)
    check("bench + gate dump written", rc == 0 and b.get("ok") and len(g.get("steps", [])) == 5 and len(g.get("names", [])) == len(gsq_t),
          f"exit {rc} bench {b.get('tok_s')} tok/s, steps {len(g.get('steps', []))}" + ("" if rc == 0 else "\n" + txt[-2000:]))
    if g.get("names"):
        gj = dict(zip(g["names"], g["grad_sq"]))
        worst = max(abs(np.sqrt(gj[n]) - np.sqrt(v)) / (np.sqrt(v) + 1e-12) for n, v in gsq_t.items() if v > 1e-12)
        check("gate dump step-1 gradient sizes = torch", worst < 1e-3, f"worst rel {worst:.2e}")
    tdump = {"config": {"trainer": "torch reference"}, "steps": [dict(g["steps"][0], **{k: parts_t[k] for k in parts_t},
                                                                       gnorm=gn_t)] + g["steps"][1:],
             "names": list(gsq_t), "grad_sq": list(gsq_t.values())} if g.get("steps") else {}
    (work / "gate_t.json").write_text(json.dumps(tdump))
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "v8_gate.py"), str(work / "gate_t.json"), str(gd)],
                       capture_output=True, text=True)
    check("tools/v8_gate.py passes the JAX dump against the torch reference", r.returncode == 0, (r.stdout + r.stderr)[-400:])

    # (the splash path needs 128-multiple blocks: too big for the tiny model; tests_jax_v8.py checks it = xla)

    # 5) splash rejected by the compiler (as Mosaic would on a TPU it does not suit): the run carries on with XLA
    #    attention, says so, and its steps are the xla run's steps
    wrap = ("import sys; sys.path.insert(0, sys.argv[1]); import jax_v8 as J\n"
            "def bad(*a, **k):\n"
            "    def score(*x, **y): raise RuntimeError('test: Mosaic rejected the splash kernel')\n"
            "    return score\n"
            "J.make_splash_core = bad\n"
            "import train_v8_jax as T; sys.exit(T.main(sys.argv[2:]))\n")
    gf, bf = work / "gate_f.json", work / "bench_f.json"
    cmd = [sys.executable, "-u", "-c", wrap, str(HERE)] + [x if x != "xla" else "splash" for x in common] + [
        "--out", str(work / "gate_f"), "--resume", str(ck0), "--bench-steps", "3", "--bench-json", str(bf), "--gate-dump", str(gf), "--fp32"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    gfd = json.loads(gf.read_text()) if gf.exists() else {}
    bfd = json.loads(bf.read_text()) if bf.exists() else {}
    evf = events(work / "gate_f" / "train_log.jsonl") if (work / "gate_f" / "train_log.jsonl").exists() else []
    same = bool(gfd.get("steps")) and [x["ce"] for x in gfd["steps"]] == [x["ce"] for x in g.get("steps", [])]
    check("splash compile failure -> XLA attention, logged, same steps as the xla run",
          r.returncode == 0 and any(e.get("event") == "attn_fallback" for e in evf) and bfd.get("attn") == "xla (splash failed)" and same,
          f"exit {r.returncode} attn {bfd.get('attn')} same {same}" + ("" if r.returncode == 0 else "\n" + (r.stdout + r.stderr)[-2500:]))

    # 6) --avg-last: training untouched (same steps, same latest.pt), avg.pt = mean of the last 3 saves, avg eval logged
    outs = {}
    for name, extra in (("avg_off", []), ("avg_on", ["--avg-last", "3"])):
        od = work / name
        rc, txt = run(common + ["--out", str(od), "--tmp-dir", str(work / f"tmp_{name}"), "--resume", str(ck0), "--max-steps", "70",
                                "--eval-every", "10", "--log-every", "1", "--selfcheck-step", "0", "--save-every-min", "0.02"] + extra)
        outs[name] = (rc, events(od / "train_log.jsonl") if (od / "train_log.jsonl").exists() else [], od, txt)
    (ra, ea, oa, ta), (rb, eb, ob, tb) = outs["avg_off"], outs["avg_on"]
    sa = [(e["step"], e.get("ce"), e.get("gnorm")) for e in ea if "event" not in e]
    sb = [(e["step"], e.get("ce"), e.get("gnorm")) for e in eb if "event" not in e]
    check("avg: both runs exit 0, identical step logs", ra == 0 and rb == 0 and sa == sb and len(sa) >= 20,
          f"exit {ra}/{rb}, {len(sa)} vs {len(sb)} steps" + ("" if rb == 0 else "\n" + tb[-2500:]))
    try:
        ma = torch.load(oa / "latest.pt", map_location="cpu", weights_only=True)["model"]
        mb = torch.load(ob / "latest.pt", map_location="cpu", weights_only=True)["model"]
        same = all(torch.equal(ma[k], mb[k]) for k in ma)
    except Exception:  # noqa: BLE001
        same = False
    check("avg: latest.pt identical with and without averaging", same)
    sv = [e for e in eb if e.get("event") == "avg_saved"]
    ok = bool(sv) and len(sv[-1]["steps"]) == 3 and len(set(sv[-1]["steps"])) == 3 and \
        abs(sum(sv[-1]["probe_sums"]) / 3 - sv[-1]["probe_avg_sum"]) <= 1e-5 * abs(sv[-1]["probe_avg_sum"]) + 1e-6
    check("avg: avg.pt = mean of 3 different saves", ok and (ob / "avg.pt").exists() and not (oa / "avg.pt").exists(),
          json.dumps(sv[-1])[:200] if sv else "no avg_saved")
    ae = [e for e in eb if e.get("event") == "avg_eval"]
    check("avg: final vs averaged eval logged", bool(ae) and np.isfinite(ae[-1]["avg_mean"]), json.dumps(ae[-1])[:200] if ae else "none")

    bad = [n for n, ok in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(bad)}/{len(RESULTS)} passed in {time.time() - t0:.0f}s" + (f"; FAILED: {bad}" if bad else ""))
    if not bad:
        shutil.rmtree(work, ignore_errors=True)
    else:
        print("kept for inspection:", work)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
