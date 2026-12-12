"""CPU unit tests for training/v8/train_v8_gpu.py: pipeline + fused head give the reference gradients,
AdamW matches the TPU maths, stochastic rounding is unbiased.   python tools/test_v8_gpu_units.py"""
import copy
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training" / "v8"))
import train_v8_gpu as G  # noqa: E402
from model_v8 import ZyrnexaConfigV8, ZyrnexaModelV8  # noqa: E402

torch.manual_seed(0)
CFG = ZyrnexaConfigV8(vocab_size=300, context_length=32, d_model=64, n_layers=4, n_heads=4, n_kv_heads=2,
                      ff_hidden=96, window=8, global_every=2, mtp_heads=2, mtp_weight=0.3, z_loss=1e-3)
B, T, ACC = 2, 32, 3
fails = 0


def check(name, ok, info=""):
    global fails
    print(("PASS " if ok else "FAIL ") + name, info)
    fails += 0 if ok else 1


def batches():
    g = torch.Generator().manual_seed(1)
    out = []
    for i in range(ACC):
        x = torch.randint(0, CFG.vocab_size, (B, T), generator=g)
        y = torch.randint(0, CFG.vocab_size, (B, T), generator=g)
        y[0, :5] = -100
        doc = None if i == 0 else torch.cat([torch.zeros(B, T // 2), torch.ones(B, T - T // 2)], 1).long()
        if doc is not None:
            y[:, T // 2 - 1] = -100
        out.append((x, y, doc))
    return out


base = ZyrnexaModelV8(CFG)
with torch.no_grad():   # non-zero MTP adapters so their path is tested too
    for m in base.mtp:
        m[1].weight.normal_(0, 0.02)
data = batches()

ref = copy.deepcopy(base).train()
ref_loss = 0.0
for x, y, d in data:
    _, loss = ref(x, y, d)[:2]
    (loss / ACC).backward()
    ref_loss += float(loss) / ACC
ref_grads = {n: p.grad.clone() for n, p in ref.named_parameters()}

for schedule in ("1f1b", "seq"):
    for head in ("fused", "plain"):
        for remat in (True, False):
            for chunk in (16, 1024):
                m = copy.deepcopy(base).train()
                cpu = torch.device("cpu")
                pipe = G.Pipe(m, cpu, cpu, split=2, remat=remat, head_mode=head, chunk=chunk, amp=False)
                S = 8.0
                gscale = S / ACC
                micros = []
                for x, y, d in data:
                    valid = y != -100
                    counts = [int(valid.sum())] + [int(valid[:, k:].sum()) for k in (1, 2)]
                    micros.append(G.Micro(x, y, d, counts))
                G.run_step(pipe, micros, gscale, schedule)
                ce = sum(float(mb.stats["ce"]) for mb in micros) / ACC
                worst = 0.0
                for n, p in m.named_parameters():
                    r = ref_grads[n]
                    err = float((p.grad / S - r).abs().max() / (r.abs().max() + 1e-12))
                    worst = max(worst, err)
                check(f"grads {schedule}/{head}/remat={remat}/chunk={chunk}", worst < 1e-4, f"max rel err {worst:.2e}")

# loss value: fused stats ce + z*.. + mtp equals the reference loss
m = copy.deepcopy(base).train()
pipe = G.Pipe(m, torch.device("cpu"), torch.device("cpu"), 2, True, "fused", 16, False)
tot = 0.0
for x, y, d in data:
    valid = y != -100
    mb = G.Micro(x, y, d, [int(valid.sum())] + [int(valid[:, k:].sum()) for k in (1, 2)])
    pipe.stage0_fwd(mb)
    pipe.stage1_fwd(mb, 1.0)
    tot += float(mb.loss) / ACC
check("loss value = model.forward loss", abs(tot - ref_loss) < 1e-5, f"{tot:.6f} vs {ref_loss:.6f}")

# eval nll = reference CE sum
m = copy.deepcopy(base).eval()
pipe = G.Pipe(m, torch.device("cpu"), torch.device("cpu"), 2, True, "fused", 16, False)
x, y, d = data[1]
nll = float(pipe.eval_nll(x, y, d))
logits = m(x, None, d)[0]
refn = float(torch.nn.functional.cross_entropy(logits.float().view(-1, CFG.vocab_size), y.view(-1), ignore_index=-100, reduction="sum"))
check("eval nll", abs(nll - refn) / refn < 1e-5, f"{nll:.4f} vs {refn:.4f}")

# AdamW vs the TPU maths (fp32 moments), 5 steps, clip active
m1, m2 = copy.deepcopy(base), copy.deepcopy(base)
opt = G.AdamW(m1, 1e-3)
mom = {n: (torch.zeros_like(p), torch.zeros_like(p)) for n, p in m2.named_parameters()}
g = torch.Generator().manual_seed(3)
for t in range(1, 6):
    grads = {n: torch.randn(p.shape, generator=g) * 0.1 for n, p in m1.named_parameters()}
    for n, p in m1.named_parameters():
        p.grad = grads[n] * 64.0          # scaled by "loss scale" 64
    gn = float(opt.grad_norm()) / 64.0
    coef = min(1.0, 1.0 / (gn + 1e-6))
    opt.step(1e-3, 1 / 64.0, coef)
    with torch.no_grad():
        bc1, bc2 = 1 - 0.9 ** t, 1 - 0.95 ** t
        for n, p in m2.named_parameters():
            gg = grads[n] * coef
            mm, vv = mom[n]
            mm.mul_(0.9).add_(gg, alpha=0.1)
            vv.mul_(0.95).addcmul_(gg, gg, value=0.05)
            if p.dim() >= 2 and not n.startswith("tok_emb"):
                p.mul_(1 - 1e-3 * 0.1)
            p.addcdiv_(mm, (vv / bc2).sqrt().add_(1e-8), value=-1e-3 / bc1)
worst = max(float((p1 - p2).abs().max()) for (_, p1), (_, p2) in zip(m1.named_parameters(), m2.named_parameters()))
upd = max(float((p2 - p0).abs().max()) for (_, p2), (_, p0) in zip(m2.named_parameters(), base.named_parameters()))
check("AdamW (bf16 moments) ~ TPU AdamW after 5 steps", worst < 0.02 * upd, f"max |dw| {worst:.2e} = {worst/upd:.2%} of the update")
check("AdamW t", opt.t == 5)

# stochastic rounding is unbiased
x = torch.full((200000,), 1.0 + 1 / 300)
mean = float(G.sr_bf16(x).float().mean())
check("sr_bf16 unbiased", abs(mean - float(x[0])) < 2e-4, f"{mean:.6f} vs {float(x[0]):.6f} (nearest {float(x[0].bfloat16()):.6f})")
check("sr_bf16 negatives", abs(float(G.sr_bf16(-x).float().mean()) + float(x[0])) < 2e-4)

print("ALL PASS" if fails == 0 else f"{fails} FAILED")
sys.exit(1 if fails else 0)
