"""Build colab/v8_colab_train.ipynb: one Colab TPU session of V8 training (train_v8_colab.py).

The notebook: installs torch_xla 2.8 (+ turns off Colab's torch_tpu plugin), logs in to Kaggle from Colab Secrets,
downloads the 9 V8 data parts + tokenizer from Kaggle, resumes from whichever is newer (the Colab checkpoint
dataset or the last Kaggle TPU session), trains, and uploads checkpoints/v8/latest.pt to the private Kaggle
dataset <user>/zyrnexa-v8-colab-ckpt every save. Kaggle TPU sessions can then resume from that dataset.
Run: python tools/build_colab_v8_runner.py --prev princeajcuyos/zyrnexa-v8-train-tpu-s5/1
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ["training/v8/train_v8_colab.py", "training/v8/train_v8_tpu.py", "training/v8/train_v8.py",
        "model/v8/model_v8.py", "tokenizer/v8/tokenizer_v8.py"]
PARTS = ["v6", "v7p1a", "v7p1b", "v7p23", "v8web-a", "v8web-b", "v8scimath", "v8code", "v8misc"]

RUNNER = r'''
import base64, glob, hashlib, json, os, re, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
T0 = time.time()
FILES = __FILES__
CFG = __CFG__
HOURS = float(os.environ.get("ZX_HOURS", CFG["hours"]))
PREV = os.environ.get("ZX_PREV", CFG["prev"])
DS = CFG["dataset"]
BASE = "/content/zx"
DATA, CAND, OUT = f"{BASE}/data", f"{BASE}/cand", f"{BASE}/ckpt"
CODE = f"{BASE}/code"
for d in (DATA, CAND, OUT, CODE):
    os.makedirs(d, exist_ok=True)


def sh(cmd, check=False):
    print("+", cmd, flush=True)
    r = subprocess.run(cmd, shell=True)
    if check and r.returncode:
        sys.exit(f"command failed ({r.returncode}): {cmd}")
    return r.returncode


for rel, (sha, b64) in FILES.items():
    data = base64.b64decode(b64)
    if hashlib.sha256(data).hexdigest() != sha:
        sys.exit(f"embedded file corrupted: {rel}")
    dst = os.path.join(CODE, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    open(dst, "wb").write(data)

# ---- 1) data + tokenizer (skipped when already here from an earlier run in this runtime)
def fetch(kernel):
    name = kernel.split("/")[-1]
    dst = f"{DATA}/{name}"
    if os.path.exists(f"{dst}/.done"):
        return name, "cached", 0
    t = time.time()
    rc = sh(f"kaggle kernels output {kernel} -p {dst} -q")
    if rc == 0:
        open(f"{dst}/.done", "w").write("ok")
    return name, rc, round(time.time() - t)

kernels = [f"{CFG['user']}/zyrnexa-v8-prep-{p}" for p in CFG["parts"]] + [f"{CFG['user']}/zyrnexa-v8-tok-128g"]
with ThreadPoolExecutor(4) as ex:
    for name, rc, sec in ex.map(fetch, kernels):
        print(f"[data] {name}: {rc} in {sec}s", flush=True)
manifests = sorted(glob.glob(f"{DATA}/**/manifest_v8_*.json", recursive=True))
tok = glob.glob(f"{DATA}/**/tokenizer_v8_128k_g3.json", recursive=True)
if len(manifests) != len(CFG["parts"]) or not tok:
    sys.exit(f"data incomplete: {len(manifests)} manifests (want {len(CFG['parts'])}), tokenizer {bool(tok)}")
print(f"[data] ready in {time.time() - T0:.0f}s; disk free {shutil.disk_usage('/content').free / 1e9:.0f} GB", flush=True)

# ---- 2) resume: the newer of the Colab checkpoint dataset and the previous Kaggle session
def last_step_from_log(path):
    step = -1
    for line in open(path, encoding="utf-8", errors="ignore"):
        if '"event": "saved"' in line or '"event": "done"' in line:
            try:
                step = max(step, int(json.loads(line)["step"]))
            except Exception:
                pass
    return step

cands = {}
if not os.path.exists(f"{OUT}/latest.pt"):
    d = f"{CAND}/ds"
    if sh(f"kaggle datasets download {DS} -f step.json -p {d} -q --force") == 0:
        for z in glob.glob(f"{d}/*.zip"):
            sh(f"cd {d} && unzip -o -q {z}")
        try:
            cands["dataset"] = int(json.load(open(f"{d}/step.json"))["step"])
        except Exception as e:
            print("no step.json in the Colab dataset:", e, flush=True)
    if PREV:
        d = f"{CAND}/kernel"
        sh(f"kaggle kernels output {PREV} -p {d} -q --file-pattern 'train_log\\.jsonl$'")
        logs = glob.glob(f"{d}/**/train_log.jsonl", recursive=True)
        if logs:
            cands["kernel"] = last_step_from_log(logs[0])
    print("[resume] candidates:", cands, flush=True)
    if not cands:
        sys.exit("no checkpoint found to resume from (refusing to start V8 from scratch)")
    best = max(cands, key=cands.get)
    t = time.time()
    if best == "dataset":
        sh(f"kaggle datasets download {DS} -f latest.pt -p {OUT} -q --force", check=True)
        for z in glob.glob(f"{OUT}/*.zip"):
            sh(f"cd {OUT} && unzip -o -q {z} && rm -f {z}")
        sh(f"kaggle datasets download {DS} -f train_log.jsonl -p {OUT} -q --force")
    else:
        d = f"{CAND}/kernel"
        sh(f"kaggle kernels output {PREV} -p {d} -q --file-pattern 'latest\\.pt$'", check=True)
        got = glob.glob(f"{d}/**/latest.pt", recursive=True)
        if not got:
            sys.exit("previous session has no latest.pt")
        shutil.move(got[0], f"{OUT}/latest.pt")
    print(f"[resume] {best} step {cands[best]} downloaded in {time.time() - t:.0f}s", flush=True)
json.dump({"id": DS, "title": DS.split("/")[1], "licenses": [{"name": "other"}]}, open(f"{OUT}/dataset-metadata.json", "w"))

# ---- 3) upload helper used after every save (private dataset; create it the first time)
open(f"{BASE}/upload.sh", "w").write(f"""#!/bin/bash
cd {OUT}
kaggle datasets version -p {OUT} -m "colab step $1" --dir-mode skip -q || kaggle datasets create -p {OUT} --dir-mode skip -q
""")

# ---- 4) train (ladder on TPU out-of-memory: smaller micro-batch, same 65,536 tokens per step)
env = dict(os.environ, PJRT_DEVICE="TPU", TORCH_DEVICE_BACKEND_AUTOLOAD="0", PYTHONUNBUFFERED="1")
rc = None
for micro, accum in CFG["ladder"]:
    left_h = HOURS - (time.time() - T0) / 3600
    if left_h < 0.75:
        print("not enough time left for another attempt", flush=True)
        break
    cmd = [sys.executable, f"{CODE}/training/v8/train_v8_colab.py", "--data-roots", DATA, "--tokenizer", tok[0],
           "--out", OUT, "--resume", f"{OUT}/latest.pt", "--batch", str(micro), "--grad-accum", str(accum),
           "--time-budget-h", f"{left_h:.2f}", "--on-save", f"bash {BASE}/upload.sh {{step}}"] + CFG["args"]
    print("[train]", " ".join(cmd), flush=True)
    rc = subprocess.run(cmd, env=env).returncode
    print(f"[train] exit {rc} (micro {micro} x accum {accum})", flush=True)
    if rc != 3:
        break
print(f"[done] exit {rc}; session {(time.time() - T0) / 3600:.2f} h", flush=True)
'''

SETUP = r'''# 2) Install PyTorch/XLA 2.8 + Kaggle CLI and log in to Kaggle from Colab Secrets
%env TORCH_DEVICE_BACKEND_AUTOLOAD=0
%env PJRT_DEVICE=TPU
!pip -q install "torch==2.8.0" "torch_xla[tpu]==2.8.0" -f https://storage.googleapis.com/libtpu-releases/index.html
!pip -q install -U kaggle
import os
from google.colab import userdata
def secret(name):
    try:
        return userdata.get(name)
    except Exception:
        return None
tok = secret("KAGGLE_API_TOKEN")
if tok:
    os.environ["KAGGLE_API_TOKEN"] = tok
else:
    os.environ["KAGGLE_USERNAME"], os.environ["KAGGLE_KEY"] = secret("KAGGLE_USERNAME"), secret("KAGGLE_KEY")
    assert os.environ["KAGGLE_KEY"], "add KAGGLE_API_TOKEN (or KAGGLE_USERNAME + KAGGLE_KEY) in Colab Secrets"
!kaggle kernels list --mine --page-size 1 > /dev/null && echo "Kaggle login OK"
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="princeajcuyos")
    ap.add_argument("--prev", required=True, help="Kaggle kernel (optionally /version) whose output holds checkpoints/v8/latest.pt")
    ap.add_argument("--hours", type=float, default=11.0)
    a = ap.parse_args()
    files = {}
    for rel in CODE:
        data = (ROOT / rel).read_bytes()
        files[rel] = (hashlib.sha256(data).hexdigest(), base64.b64encode(data).decode())
    cfg = {"user": a.user, "prev": a.prev, "hours": a.hours, "parts": PARTS, "dataset": f"{a.user}/zyrnexa-v8-colab-ckpt",
           "ladder": [[8, 8], [4, 16], [2, 32]],
           "args": ["--preset", "1B", "--ctx", "1024", "--lr", "2e-4", "--warmup", "150", "--eval-every", "250",
                    "--val-windows", "16", "--save-every-min", "120"]}
    runner = RUNNER.replace("__FILES__", repr(files)).replace("__CFG__", repr(cfg))
    run_cell = ("# 3) Train. Keep this browser tab open (Colab stops idle sessions). Checkpoints go to the private Kaggle\n"
                f"# dataset {cfg['dataset']} every ~2 h and at the end.\n"
                f"RUNNER_B64 = {base64.b64encode(runner.encode()).decode()!r}\n"
                "import base64\nopen('/content/run_colab.py', 'wb').write(base64.b64decode(RUNNER_B64))\n"
                "!python /content/run_colab.py")
    info = ("# 1) What did Colab give us? (must say v5e-1 or bigger)\n"
            "import os, shutil\nprint(os.environ.get('TPU_ACCELERATOR_TYPE'), '| RAM GB', round(os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1e9),\n"
            "      '| disk free GB', round(shutil.disk_usage('/content').free / 1e9))")

    def cell(src):
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}

    md = ("# ZYRNEXA V8 - Colab TPU training session\n"
          "1. Runtime > Change runtime type > **v5e-1 TPU** (or bigger).\n"
          "2. Secrets (key icon, left): add `KAGGLE_API_TOKEN` (kaggle.com > Settings > API > Generate New Token) "
          "and switch on *Notebook access*.\n"
          "3. Run the cells in order. Keep the tab open. Training stops by itself before the time limit and uploads "
          f"the checkpoint to the private Kaggle dataset `{cfg['dataset']}`.\n\n"
          f"Resumes from the newer of that dataset and `{a.prev}`.")
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"accelerator": "TPU", "colab": {"provenance": []}, "kernelspec": {"name": "python3", "display_name": "Python 3"}},
          "cells": [{"cell_type": "markdown", "metadata": {}, "source": md}, cell(info), cell(SETUP), cell(run_cell)]}
    out = ROOT / "colab/v8_colab_train.ipynb"
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    (ROOT / "colab/run_colab_preview.py").write_text(runner, encoding="utf-8")
    print("built", out, f"{out.stat().st_size / 1e3:.0f} KB")


if __name__ == "__main__":
    main()
