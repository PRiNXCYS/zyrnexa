"""HostAdamW == train_v8_tpu.ShardedAdamW maths (reference written out, foreach=False style)."""
import sys, math, torch
sys.path.insert(0, "training/v8")
from train_v8_colab import HostAdamW
torch.manual_seed(0)
shapes = {"tok_emb.weight": (50, 16), "blocks.0.w": (33, 17), "norm.weight": (16,), "head.weight": (50, 16)}
P = {n: torch.randn(s) for n, s in shapes.items()}
named = [(n, P[n], len(s) >= 2 and not n.startswith("tok_emb")) for n, s in shapes.items()]
opt = HostAdamW(named, chunk=100, threads=3)
ref_w = {n: P[n].clone() for n in P}; ref_m = {n: torch.zeros_like(P[n]) for n in P}; ref_v = {n: torch.zeros_like(P[n]) for n in P}
b1, b2, eps, wd = 0.9, 0.95, 1e-8, 0.1
worst = 0.0
for t in range(1, 6):
    grads = {n: torch.randn(shapes[n]).to(torch.bfloat16) for n in shapes}
    gnorm = math.sqrt(sum(float(g.float().pow(2).sum()) for g in grads.values()))
    coef = min(1.0, 1.0 / (gnorm + 1e-6)); lr = 2e-4 * t
    out = opt.step(grads, lr, coef)
    bc1, bc2 = 1 - b1 ** t, 1 - b2 ** t
    for n, _, d in named:
        g = grads[n].float() * coef
        ref_m[n].mul_(b1).add_(g, alpha=1 - b1); ref_v[n].mul_(b2).addcmul_(g, g, value=1 - b2)
        if d: ref_w[n].mul_(1 - lr * wd)
        ref_w[n].addcdiv_(ref_m[n], (ref_v[n] / bc2).sqrt().add_(eps), value=-lr / bc1)
        worst = max(worst, float((opt.w[n] - ref_w[n]).abs().max() / ref_w[n].abs().max()))
        assert torch.equal(out[n], opt.w[n].to(torch.bfloat16)), n
print("max relative diff vs reference:", worst)
assert worst < 1e-6, worst
print("HostAdamW OK")
