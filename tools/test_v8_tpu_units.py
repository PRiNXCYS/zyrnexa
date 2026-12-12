"""Unit checks for training/v8/train_v8_tpu.py on PJRT CPU with 8 fake devices (Kali venv ~/xla28 = Kaggle's torch_xla 2.8).
  PJRT_DEVICE=CPU CPU_NUM_DEVICES=8 ~/xla28/bin/python tools/test_v8_tpu_units.py"""
import copy, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training" / "v8"))
import train_v8_tpu as T
from model_v8 import ZyrnexaConfigV8, ZyrnexaModelV8
import torch_xla, torch_xla.core.xla_model as xm, torch_xla.runtime as xr, torch_xla.distributed.spmd as xs
import torch_xla.debug.metrics as met
xr.use_spmd()
N = xr.global_runtime_device_count(); assert N == 8, N
mesh = xs.Mesh(np.arange(N), (N, 1), ("fsdp", "model")); xs.set_global_mesh(mesh)
dev = torch_xla.device()
fails = []
def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info, flush=True)
    if not ok: fails.append(name)

cfg = ZyrnexaConfigV8(vocab_size=512, context_length=64, d_model=64, n_layers=4, n_heads=4, n_kv_heads=2, ff_hidden=128, window=16, global_every=2)
torch.manual_seed(0)
ref = ZyrnexaModelV8(cfg)
for m_ in ref.mtp: torch.nn.init.normal_(m_[1].weight, std=0.02)   # non-zero so MTP grads are tested
B, Tn = 16, 64
x = torch.randint(0, 512, (B, Tn)); y = torch.randint(0, 512, (B, Tn)); y[:, 5] = -100
d = torch.zeros(B, Tn, dtype=torch.long); d[:, 30:] = 1; d[::2, 50:] = 2

def xla_copy(remat):
    m = copy.deepcopy(ref); sh = T.Sharded(m, mesh, xs, N, remat=remat)
    T.move_sharded(m, dev, sh)
    m.train(); return m, sh

# A: loss + grads equal to the original model (fp32)
ref.train(); ref.zero_grad()
_, loss_ref = ref(x, y, d); loss_ref.backward()
gref = {n: p.grad.clone() for n, p in ref.named_parameters()}
for remat in (False, True):
    m, sh = xla_copy(remat)
    xd, yd, dd = [sh.batch_spec(t.to(dev)) for t in (x, y, d)]
    _, loss, parts = sh.forward(xd, yd, dd); loss.backward(); xm.mark_step()
    check(f"A loss equal (remat={remat})", abs(float(loss) - float(loss_ref)) < 1e-4, f"{float(loss):.6f} vs {float(loss_ref):.6f}")
    worst = max(float((p.grad.cpu() - gref[n]).abs().max() / (gref[n].abs().max() + 1e-12)) for n, p in m.named_parameters())
    check(f"A grads equal (remat={remat})", worst < 1e-3, f"worst rel diff {worst:.2e}")
    if remat:
        spec = torch_xla._XLAC._get_xla_sharding_spec(m.blocks[0].mlp.w_gate.weight)
        check("A param sharded", spec.startswith("{devices=[8,1]"), spec)

# B: bf16 autocast + remat vs bf16 no remat
outs = {}
for remat in (False, True):
    m, sh = xla_copy(remat)
    xd, yd, dd = [sh.batch_spec(t.to(dev)) for t in (x, y, d)]
    with torch.autocast("xla", dtype=torch.bfloat16):
        _, loss, _ = sh.forward(xd, yd, dd)
    loss.backward(); xm.mark_step()
    outs[remat] = (float(loss), m.blocks[1].attn.q.weight.grad.cpu())
check("B autocast loss close", abs(outs[True][0] - outs[False][0]) < 1e-2, f"{outs[True][0]:.4f} vs {outs[False][0]:.4f}")
rel = float((outs[True][1] - outs[False][1]).norm() / outs[False][1].norm())
check("B autocast remat grads close", rel < 5e-2, f"rel {rel:.3e}")
check("B autocast loss sane", abs(outs[False][0] - float(loss_ref)) < 0.1, f"{outs[False][0]:.4f} vs fp32 {float(loss_ref):.4f}")

# C/D/E: optimizer vs torch AdamW + clip, sharding of moments/grads, compile stability under a changing lr
refo = copy.deepcopy(ref)
decay = [p for n, p in refo.named_parameters() if p.dim() >= 2 and not n.startswith("tok_emb")]
nodecay = [p for n, p in refo.named_parameters() if not (p.dim() >= 2 and not n.startswith("tok_emb"))]
topt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": nodecay, "weight_decay": 0.0}], lr=1e-3, betas=(0.9, 0.95), eps=1e-8, foreach=False)
m, sh = xla_copy(True)
opt = T.ShardedAdamW(m, sh, 1e-3, wd=0.1)
xm.mark_step()
c_hist = []
for s in range(12):
    lr = 1e-3 * (s + 1) / 12 * (5.0 if s % 3 == 0 else 1.0)   # big lr spikes so clipping/decay matter
    torch.manual_seed(100 + s)
    xb = torch.randint(0, 512, (B, Tn)); yb = torch.randint(0, 512, (B, Tn))
    refo.zero_grad(); _, l = refo(xb, yb, d); (l * 3).backward()     # *3: makes grad norm > 1 -> clipping active
    torch.nn.utils.clip_grad_norm_(refo.parameters(), 1.0)
    for g in topt.param_groups: g["lr"] = lr
    topt.step()
    opt.zero_grad()
    for i in range(2):   # grad accumulation of the same batch halves (sum = same grads)
        xd, yd, dd = [sh.batch_spec(t.to(dev)) for t in (xb, yb, d)]
        _, lx, _ = sh.forward(xd, yd, dd); (lx * 1.5).backward()
        for _, p, _ in opt.params: sh.shard(p.grad, sh.spec(p))
        xm.mark_step()
    opt.step(lr); xm.mark_step()
    c_hist.append(int(met.metric_data("CompileTime")[0]))
worst = max(float((p.detach().cpu() - dict(refo.named_parameters())[n].detach()).abs().max()) for n, p in m.named_parameters())
check("C ShardedAdamW == torch AdamW + clip (12 steps)", worst < 2e-5, f"max abs diff {worst:.2e}")
for nm in ("m", "v"):
    spec = torch_xla._XLAC._get_xla_sharding_spec(getattr(opt, nm)["head.weight"])
    check(f"D moment {nm} sharded", spec.startswith("{devices=[8,1]"), spec)
check("E compiles stop growing (lr changes every step)", c_hist[3] == c_hist[-1], f"compile counts per step {c_hist}")
print("\nALL PASS" if not fails else f"\nFAILED: {fails}")
sys.exit(1 if fails else 0)
