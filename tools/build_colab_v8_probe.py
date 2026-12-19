"""Build colab/v8_colab_probe.ipynb: measures what a Colab TPU runtime gives and whether V8 (1.5B) can train on ONE
chip with bf16 weights/grads on the TPU and the fp32 AdamW step offloaded to host RAM. No checkpoint, no data needed."""
import base64, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
model_b64 = base64.b64encode((ROOT / "model/v8/model_v8.py").read_bytes()).decode()

c1 = r'''# 1) What did Colab give us?
import os, subprocess, sys, json, shutil
def sh(c):
    try: return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=120).stdout.strip()
    except Exception as e: return repr(e)
INFO = {
  "tpu_env": {k: v for k, v in os.environ.items() if "TPU" in k or "ACCELERATOR" in k},
  "host_ram_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1),
  "cpus": os.cpu_count(),
  "disk_free_gb": round(shutil.disk_usage("/content").free / 1e9, 1),
  "python": sys.version.split()[0],
  "pip": sh("pip list 2>/dev/null | grep -iE '^(torch|torch-xla|torch_xla|jax|jaxlib|libtpu)[ -]'"),
}
print(json.dumps(INFO, indent=1))'''

c2 = r'''# 2) PyTorch/XLA (our V8 trainer uses torch_xla 2.8). Installs only if missing; takes ~2-4 min.
try:
    import torch_xla
    print("torch_xla already here:", torch_xla.__version__)
except Exception:
    !pip -q install "torch==2.8.0" "torch_xla[tpu]==2.8.0" -f https://storage.googleapis.com/libtpu-releases/index.html
    print("installed - if the next cell fails to import torch_xla, do Runtime > Restart session and run cells 1, 3, 4")'''

c3 = r'''# 3) Can V8 (1.5B) do forward+backward on one chip? bf16 weights, rematerialisation, ctx 1024.
import base64, time, os, json, torch, gc
os.environ.setdefault("PJRT_DEVICE", "TPU")
import torch_xla, torch_xla.core.xla_model as xm
from torch_xla.utils.checkpoint import checkpoint as xla_ckpt
import torch.nn.functional as F
open("model_v8.py", "wb").write(base64.b64decode(MODEL_B64))
import importlib, model_v8; importlib.reload(model_v8)
dev = torch_xla.device()
RES = {"device": str(dev), "n_devices": len(xm.get_xla_supported_devices() or [])}
def mem():
    try: return {k: (round(v / 1e9, 2) if isinstance(v, (int, float)) and v > 1e6 else v) for k, v in xm.get_memory_info(dev).items()}
    except Exception as e: return repr(e)[:120]
cfg = model_v8.ZyrnexaConfigV8()
torch.manual_seed(0)
m = model_v8.ZyrnexaModelV8(cfg).to(torch.bfloat16)
RES["params_b"] = round(sum(p.numel() for p in m.parameters()) / 1e9, 3)
m = m.to(dev); m.rope_cos = m.rope_cos.to(dev); m.rope_sin = m.rope_sin.to(dev); m.train()
RES["mem_after_weights"] = mem()

def fwd(idx, tgt):
    t = idx.size(1); x = m.tok_emb(idx)
    cos, sin = m.rope_cos[:t], m.rope_sin[:t]
    local, glob = m.masks(t, idx.device, None)
    for blk in m.blocks:
        x = xla_ckpt(blk, x, glob if blk.is_global else local, cos, sin)
    v = cfg.vocab_size
    lg = m.head(m.norm_f(x))
    loss = F.cross_entropy(lg.float().view(-1, v), tgt.view(-1))
    for k, ad in enumerate(m.mtp, start=1):
        lk = m.head(m.norm_f(x[:, :-k] + ad(x[:, :-k])))
        loss = loss + cfg.mtp_weight / len(m.mtp) * F.cross_entropy(lk.float().reshape(-1, v), tgt[:, k:].reshape(-1))
    return loss

RES["bench"] = {}
for b in (1, 2, 4, 8):
    try:
        idx = torch.randint(0, cfg.vocab_size, (b, 1024), device=dev); tgt = torch.randint(0, cfg.vocab_size, (b, 1024), device=dev)
        for i in range(7):
            if i == 2: xm.wait_device_ops(); t0 = time.time()
            loss = fwd(idx, tgt); loss.backward(); xm.mark_step()
        xm.wait_device_ops(); dt = (time.time() - t0) / 5
        RES["bench"][b] = {"tok_s": round(b * 1024 / dt), "s_per_micro": round(dt, 3), "loss": round(float(loss), 3), "mem": mem()}
        print(b, RES["bench"][b], flush=True)
        for p in m.parameters(): p.grad = None
    except Exception as e:
        RES["bench"][b] = {"error": repr(e)[:300]}; print(b, "FAILED", repr(e)[:300], flush=True); break
print(json.dumps(RES))'''

c4 = r'''# 4) Cost of the host-RAM optimizer step (exact fp32 AdamW, same maths as the Kaggle trainer), measured on a
# 200M-element slice and scaled to the full model.
import torch, time
N = 200_000_000; P = RES["params_b"] * 1e9; torch.set_num_threads(os.cpu_count())
g_dev = torch.randn(N, dtype=torch.bfloat16, device=dev); xm.mark_step(); xm.wait_device_ops()
t = time.time(); g = g_dev.cpu(); d2h = time.time() - t
w, mm, vv = torch.zeros(N), torch.zeros(N), torch.zeros(N)
t = time.time()
gf = g.float(); mm.mul_(0.9).add_(gf, alpha=0.1); vv.mul_(0.95).addcmul_(gf, gf, value=0.05)
w.mul_(1 - 2e-5); w.addcdiv_(mm, vv.sqrt().add_(1e-8), value=-2e-4); wb = w.to(torch.bfloat16)
adam = time.time() - t
t = time.time(); wd = wb.to(dev); xm.mark_step(); xm.wait_device_ops(); h2d = time.time() - t
s = P / N
RES["offload"] = {"grads_to_host_s": round(d2h * s, 1), "cpu_adamw_s": round(adam * s, 1), "weights_to_tpu_s": round(h2d * s, 1),
                  "host_ram_needed_gb": round(P * 12 / 1e9 + 6, 1), "host_ram_have_gb": INFO["host_ram_gb"]}
best = max((v["tok_s"] for v in RES["bench"].values() if "tok_s" in v), default=0)
step_tokens = 65536
if best:
    train_s = step_tokens / best; opt_s = sum(RES["offload"][k] for k in ("grads_to_host_s", "cpu_adamw_s", "weights_to_tpu_s"))
    RES["estimate"] = {"tok_s_with_offload": round(step_tokens / (train_s + opt_s)), "kaggle_v5e8_tok_s": 17000}
del g_dev, wd, w, mm, vv, g, gf, wb; gc.collect()
print("\n==== COPY EVERYTHING BELOW THIS LINE AND SEND IT TO CLAUDE ====")
print(json.dumps({"info": INFO, "res": RES}))'''

def cell(src): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}
nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"accelerator": "TPU", "colab": {"provenance": []}, "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "cells": [{"cell_type": "markdown", "metadata": {}, "source":
                 "# ZYRNEXA V8 - Colab TPU probe\nRuntime > Change runtime type > **TPU** (pick the biggest TPU offered), then Runtime > Run all. "
                 "Takes ~10-20 min. Send Claude the last printed line. Uses random numbers only: no checkpoint, no data, no secrets."},
                cell(c1), cell(c2), cell(f"MODEL_B64 = {model_b64!r}\n" + c3), cell(c4)]}
out = ROOT / "colab/v8_colab_probe.ipynb"
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("built", out)
