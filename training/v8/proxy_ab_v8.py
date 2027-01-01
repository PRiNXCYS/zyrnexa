"""
Side-by-side tests on a small V8-shaped proxy model (one GPU each), for changes the strict gate cannot judge because
they change the training maths: other optimizers, bigger steps, lighter multi-token heads. V8's real question is
"switch MID-RUN?", so every test is:
  base:   train the proxy with V8's settings (AdamW, constant lr after warmup) for --tokens tokens, save it;
  branch: from that same checkpoint, continue with ONE change for --tokens tokens (same data stream), logging the
          main validation loss (next-token CE only, the number V8 is judged by) every --eval-tokens tokens.
Branches are compared at EQUAL tokens. A change is worth trying on V8 only if it ends clearly lower than the
"adamw" branch (the control: V8 unchanged).

  python training/v8/proxy_ab_v8.py base   --data-roots R --tokenizer T --out runs/base --tokens 2e8
  python training/v8/proxy_ab_v8.py branch --data-roots R --tokenizer T --init runs/base/proxy.pt --out runs/muon \
         --optim muon --tokens 1e8

Variants: --optim adamw|muon|sfadamw, --batch (sequences per step; with --lr for the bigger-step test),
--mtp full|off|stride4|cluster<K> (multi-token heads: as V8 / none / every 4th position, unbiased /
O1: predict the future word's group out of K, built by k-means of the output head, instead of the word itself).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train_v8 import Sampler, load_parts, val_batches  # noqa: E402  (also puts model/v8 + tokenizer/v8 on sys.path)
from model_v8 import ZyrnexaConfigV8, ZyrnexaModelV8  # noqa: E402
from tokenizer_v8 import ZyrnexaTokenizerV8  # noqa: E402


def proxy_config(vocab: int, a) -> ZyrnexaConfigV8:
    return ZyrnexaConfigV8(vocab_size=vocab, context_length=a.ctx, d_model=a.d, n_layers=a.layers, n_heads=a.heads,
                           n_kv_heads=max(1, a.heads // 4), ff_hidden=int(a.d * 2.75) // 64 * 64, window=a.ctx // 2,
                           global_every=4, mtp_heads=2, mtp_weight=0.3, z_loss=1e-4)


SAMPLE_FLOOR = 0.1      # O2: every position keeps at least this chance of a full-head loss


def losses(m: ZyrnexaModelV8, x, y, d, mtp: str, gen: torch.Generator | None, head: str = "full"):
    """V8's objective (main CE + z-loss + mtp_weight * mean MTP CE), with the MTP part as chosen."""
    cfg = m.config
    b, t = x.shape
    h = m.tok_emb(x)
    cos, sin = m.rope_cos[:t], m.rope_sin[:t]
    local, glob = m.masks(t, x.device, d)
    for blk in m.blocks:
        h = blk(h, glob if blk.is_global else local, cos, sin)
    hn = m.norm_f(h)
    if head.startswith("sampled") and m.training:          # O2: full 128k CE only on a surprise-weighted sample
        rate = float(head[7:]) / 100
        yv = y.reshape(-1)
        valid = yv != -100
        lc = m.cl_main(hn).float().reshape(-1, m.cl_main.out_features)
        tc = torch.where(valid, m.cl_map[yv.clamp(min=0)], torch.full_like(yv, -100))
        ce_c = F.cross_entropy(lc, tc, ignore_index=-100, reduction="none")      # cheap word-group surprise
        with torch.no_grad():
            d = ce_c.detach()
            pr = (rate * d / d[valid].mean().clamp(min=1e-6)).clamp(min=SAMPLE_FLOOR, max=1.0)
            pick = (torch.rand(pr.shape, device=pr.device, generator=None) < pr) & valid
        idx = pick.nonzero().squeeze(1)
        lg = m.head(hn.reshape(-1, hn.size(-1))[idx]).float()
        ce_i = F.cross_entropy(lg, yv[idx], reduction="none")
        nval = valid.sum().clamp(min=1)
        ce = (ce_i / pr[idx]).sum() / nval                                       # unbiased for the mean main CE
        lse = torch.logsumexp(lg, -1)
        z = ((lse.pow(2)) / pr[idx]).sum() / nval
        loss = ce + cfg.z_loss * z + 0.1 * ce_c[valid].mean()                    # + the small group head's own loss
        ce = ce.detach()
        v = m.head.out_features
    else:
        logits = m.head(hn).float()
        v = logits.size(-1)
        ce = F.cross_entropy(logits.view(-1, v), y.view(-1), ignore_index=-100)
        valid = (y.view(-1) != -100).float()
        lse = torch.logsumexp(logits.view(-1, v), -1)
        z = (lse.pow(2) * valid).sum() / valid.sum().clamp(min=1)
        loss = ce + cfg.z_loss * z
    if mtp != "off":
        tot = 0.0
        for k, ad in enumerate(m.mtp, start=1):
            hk, tk = h[:, :-k], y[:, k:]
            if mtp == "stride4":                    # every 4th position from a random offset: same mean, 1/4 the cost
                off = int(torch.randint(0, 4, (1,), generator=gen))
                hk, tk = hk[:, off::4], tk[:, off::4]
            hk = m.norm_f(hk + ad(hk))
            if mtp.startswith("cluster"):                # O1: predict the target's word group, not the word
                lk = m.cl_heads[k - 1](hk).float()
                tk = torch.where(tk >= 0, m.cl_map[tk.clamp(min=0)], tk)
                tot = tot + F.cross_entropy(lk.reshape(-1, lk.size(-1)), tk.reshape(-1), ignore_index=-100)
            else:
                lk = m.head(hk).float()
                tot = tot + F.cross_entropy(lk.reshape(-1, v), tk.reshape(-1), ignore_index=-100)
        loss = loss + cfg.mtp_weight * tot / len(m.mtp)
    return loss, float(ce.detach())


@torch.no_grad()
def add_cluster_heads(m: ZyrnexaModelV8, k: int, iters: int = 15, seed: int = 0, main: bool = False) -> None:
    """O1 set-up: k-means (cosine) of the output head's rows into k word groups; one small head per MTP head,
    started at the group centroids, so its first guesses equal the full head's group-summed preference."""
    w = m.head.weight.float()
    x = F.normalize(w, dim=1)
    g = torch.Generator(device="cpu").manual_seed(seed)
    c = x[torch.randperm(x.size(0), generator=g)[:k].to(x.device)].clone()
    for _ in range(iters):
        assign = torch.cat([(x[i:i + 16384] @ c.T).argmax(1) for i in range(0, x.size(0), 16384)])
        cnt = torch.bincount(assign, minlength=k).float()
        new = torch.zeros_like(c).index_add_(0, assign, x)
        empty = cnt == 0
        new[~empty] /= cnt[~empty, None]
        new[empty] = x[torch.randint(0, x.size(0), (int(empty.sum()),), generator=g).to(x.device)]
        c = F.normalize(new, dim=1)
    cen = torch.zeros(k, w.size(1), device=w.device).index_add_(0, assign, w)
    cen /= torch.bincount(assign, minlength=k).clamp(min=1).float()[:, None]
    m.cl_map = assign.long()
    if main:                                             # O2's surprise head on the main position
        m.cl_main = torch.nn.Linear(w.size(1), k, bias=False).to(w.device)
        m.cl_main.weight.copy_(cen)
    else:
        m.cl_heads = torch.nn.ModuleList([torch.nn.Linear(w.size(1), k, bias=False).to(w.device) for _ in m.mtp])
        for h in m.cl_heads:
            h.weight.copy_(cen)
    print(json.dumps({"clusters": k, "largest": int(torch.bincount(assign).max()), "empty": int((torch.bincount(assign, minlength=k) == 0).sum())}), flush=True)


# ---------------------------------------------------------------- optimizers
def split_params(m):
    """Muon takes the hidden matrices (attention + MLP + MTP adapters); AdamW the rest (embedding, head, norms)."""
    mu, rest = [], []
    for n, p in m.named_parameters():
        (mu if p.dim() == 2 and not n.startswith(("tok_emb", "head")) else rest).append((n, p))
    return mu, rest


def newton_schulz(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.float()
    tr = x.size(0) > x.size(1)
    if tr:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        s = x @ x.T
        x = a * x + (b * s + c * s @ s) @ x
    return x.T if tr else x


class Muon:
    """Muon on the hidden matrices (EMA momentum, Nesterov, update RMS matched to AdamW: 0.2 * sqrt(max dim)) +
    AdamW on the rest; same lr and weight decay as AdamW, so it is a drop-in switch."""

    def __init__(self, m, lr, wd, mu=0.95, adam_state=None):
        self.lr, self.wd, self.mu = lr, wd, mu
        mp, rest = split_params(m)
        self.mats = [p for _, p in mp]
        self.mom = {}
        for n, p in mp:                               # start the momentum from AdamW's first moment (same EMA form)
            st = (adam_state or {}).get(n)
            self.mom[p] = st["exp_avg"].clone() if st is not None else torch.zeros_like(p)
        self.adam = torch.optim.AdamW([{"params": [p for n, p in rest if p.dim() >= 2 and not n.startswith("tok_emb")], "weight_decay": wd},
                                       {"params": [p for n, p in rest if p.dim() < 2 or n.startswith("tok_emb")], "weight_decay": 0.0}],
                                      lr=lr, betas=(0.9, 0.95), eps=1e-8)
        if adam_state:
            names = {p: n for n, p in rest}
            for grp in self.adam.param_groups:
                for p in grp["params"]:
                    st = adam_state.get(names[p])
                    if st is not None:
                        self.adam.state[p] = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in st.items()}

    @torch.no_grad()
    def step(self, lr):
        for grp in self.adam.param_groups:
            grp["lr"] = lr
        self.adam.step()
        for p in self.mats:
            if p.grad is None:
                continue
            m = self.mom[p]
            m.lerp_(p.grad, 1 - self.mu)
            u = newton_schulz(p.grad.lerp(m, self.mu)) * (0.2 * math.sqrt(max(p.shape)))
            p.mul_(1 - lr * self.wd).add_(u.to(p.dtype), alpha=-lr)

    def zero_grad(self):
        self.adam.zero_grad(set_to_none=True)
        for p in self.mats:
            p.grad = None


class ScheduleFreeAdamW:
    """Schedule-free AdamW (Defazio et al. 2024). Gradients are taken at y = (1-b1) z + b1 x; x is the running average
    the model is evaluated with. Mid-run start: z = x = the current weights, v = AdamW's second moment."""

    def __init__(self, m, lr, wd, b1=0.9, b2=0.95, eps=1e-8, adam_state=None):
        self.ps = [(n, p) for n, p in m.named_parameters()]
        self.lr, self.wd, self.b1, self.b2, self.eps = lr, wd, b1, b2, eps
        self.dec = {p: (p.dim() >= 2 and not n.startswith("tok_emb")) for n, p in self.ps}
        self.z = {p: p.detach().clone() for _, p in self.ps}
        self.x = {p: p.detach().clone() for _, p in self.ps}
        self.v = {p: ((adam_state or {}).get(n, {}).get("exp_avg_sq", torch.zeros_like(p))).clone() for n, p in self.ps}
        self.t, self.wsum = 0, 0.0

    @torch.no_grad()
    def step(self, lr):
        self.t += 1
        self.wsum += lr * lr
        c = lr * lr / self.wsum
        bc2 = 1 - self.b2 ** (self.t + 1000)          # mid-run: v is already warm
        for _, p in self.ps:
            if p.grad is None:
                continue
            g = p.grad.float()
            v = self.v[p].mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
            upd = g / ((v / bc2).sqrt() + self.eps)
            if self.dec[p]:
                upd = upd + self.wd * p.float()         # decay at y, as in the paper's AdamW variant
            z = self.z[p].sub_(upd, alpha=lr)
            x = self.x[p].lerp_(z, c)
            p.copy_(((1 - self.b1) * z + self.b1 * x).to(p.dtype))

    def zero_grad(self):
        for _, p in self.ps:
            p.grad = None

    def swap_to_x(self):                                 # evaluate (and save) the averaged weights
        saved = {p: p.detach().clone() for _, p in self.ps}
        with torch.no_grad():
            for _, p in self.ps:
                p.copy_(self.x[p])
        return saved


class AdamWStep:
    """V8's optimizer (AdamW, betas 0.9/0.95, decay on matrices except the embedding), resumable from a base save."""

    def __init__(self, m, lr, wd, adam_state=None):
        dec = [p for n, p in m.named_parameters() if p.dim() >= 2 and not n.startswith("tok_emb")]
        nodec = [p for n, p in m.named_parameters() if not (p.dim() >= 2 and not n.startswith("tok_emb"))]
        self.opt = torch.optim.AdamW([{"params": dec, "weight_decay": wd}, {"params": nodec, "weight_decay": 0.0}],
                                     lr=lr, betas=(0.9, 0.95), eps=1e-8)
        names = {p: n for n, p in m.named_parameters()}
        if adam_state:
            for grp in self.opt.param_groups:
                for p in grp["params"]:
                    st = adam_state.get(names[p])
                    if st is not None:
                        self.opt.state[p] = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in st.items()}
        self.names = names

    def step(self, lr):
        for grp in self.opt.param_groups:
            grp["lr"] = lr
        self.opt.step()

    def zero_grad(self):
        self.opt.zero_grad(set_to_none=True)

    def state_by_name(self):
        return {self.names[p]: {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in s.items()}
                for p, s in self.opt.state.items()}


# ---------------------------------------------------------------- run
@torch.no_grad()
def evaluate(m, vb, dev) -> float:
    m.eval()
    tot, n = 0.0, 0
    for name, bs in vb.items():
        for x, y, d in bs:
            x, y = x.to(dev), y.to(dev)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                _, ce = losses(m, x, y, None if d is None else d.to(dev), "off", None)
            tot, n = tot + ce, n + 1
    m.train()
    return tot / max(1, n)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["base", "branch"])
    ap.add_argument("--data-roots", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default="", help="branch: the base checkpoint")
    ap.add_argument("--tokens", type=float, default=1e8)
    ap.add_argument("--eval-tokens", type=float, default=1e7)
    ap.add_argument("--optim", default="adamw", choices=["adamw", "muon", "sfadamw"])
    ap.add_argument("--mtp", default="full", help="full | off | stride4 | cluster<K> (O1)")
    ap.add_argument("--head", default="full", help="full | sampled<pct> (O2: full-vocab loss on ~pct%% of positions, surprise-weighted, unbiased)")
    ap.add_argument("--head-clusters", type=int, default=1024, help="O2: word groups of the cheap surprise head")
    ap.add_argument("--batch", type=int, default=32, help="sequences per optimizer step")
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1234, help="data stream seed (keep equal across branches)")
    ap.add_argument("--val-per-source", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--hours", type=float, default=11.0)
    ap.add_argument("--decay", action="store_true", help="branch: lr falls linearly to 0 over the branch (a cooldown)")
    ap.add_argument("--hq-roots", default="", help="high-quality parts, used for training only when --hq-share > 0")
    ap.add_argument("--hq-share", type=float, default=0.0, help="sampling share of the --hq-roots data (validation never changes)")
    a = ap.parse_args(argv)
    t0 = time.time()
    dev = torch.device(a.device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = ZyrnexaTokenizerV8.load(a.tokenizer)
    roots = [Path(r) for r in a.data_roots.split(",")]
    tr, w = load_parts(roots, "train")
    va, _ = load_parts(roots, "validation")             # validation: the main parts only, in every run
    if a.hq_share > 0:
        import fast_v8                                    # noqa: E402  (V8's own share rule)
        htr, hw = load_parts([Path(r) for r in a.hq_roots.split(",")], "train")
        tr.update(htr)
        w.update(hw)
        w, info = fast_v8.apply_hq_share(w, {n: len(x) for n, x in tr.items()}, list(htr), a.hq_share)
        print(json.dumps({"hq": {k: v for k, v in info.items() if k != "hq_sources"}}), flush=True)
    vb = val_batches(va, a.ctx, a.val_per_source)
    torch.manual_seed(0)
    m = ZyrnexaModelV8(proxy_config(tok.vocab_size, a)).to(dev)
    adam_state, step0, tok0 = None, 0, 0
    if a.mode == "branch":
        ck = torch.load(a.init, map_location=dev, weights_only=False)
        m.load_state_dict(ck["model"])
        adam_state, step0, tok0 = ck["adam"], ck["step"], ck["tokens"]
        data_seed = a.seed + 1                            # branches share one stream, different from the base's
        if a.mtp.startswith("cluster"):
            add_cluster_heads(m, int(a.mtp[7:]))
        if a.head.startswith("sampled"):
            add_cluster_heads(m, a.head_clusters, main=True)
    else:
        data_seed = a.seed
    names = {p: n for n, p in m.named_parameters()}
    if a.optim == "adamw":
        opt = AdamWStep(m, a.lr, a.wd, adam_state)
    elif a.optim == "muon":
        opt = Muon(m, a.lr, a.wd, adam_state=adam_state)
    else:
        opt = ScheduleFreeAdamW(m, a.lr, a.wd, adam_state=adam_state)
    fp16 = dev.type == "cuda"
    scale = 2.0 ** 14 if fp16 else 1.0                   # own dynamic loss scale: one rule for every optimizer
    good = 0
    sampler = Sampler(tr, w, a.ctx, a.micro, data_seed, 0.5)
    gen = torch.Generator().manual_seed(data_seed)
    accum = max(1, a.batch // a.micro)
    tok_step = accum * a.micro * a.ctx
    steps = int(a.tokens // tok_step)
    curve = []
    ev_every = max(1, int(a.eval_tokens // tok_step))

    def record(st):
        if isinstance(opt, ScheduleFreeAdamW):
            saved = opt.swap_to_x()
            vl = evaluate(m, vb, dev)
            with torch.no_grad():
                for p, s in saved.items():
                    p.copy_(s)
        else:
            vl = evaluate(m, vb, dev)
        rec = {"step": st, "tokens": tok0 + st * tok_step, "branch_tokens": st * tok_step, "val_ce": round(vl, 4),
               "min": round((time.time() - t0) / 60, 1)}
        curve.append(rec)
        print(json.dumps(rec), flush=True)
        (out / "curve.json").write_text(json.dumps({"args": vars(a), "curve": curve}, indent=1))

    record(0)
    st = 0
    for st in range(1, steps + 1):
        lr = a.lr * (min(1.0, (step0 + st) / a.warmup) if a.mode == "base" else
                     (1.0 - (st - 1) / steps) if a.decay else 1.0)
        for _ in range(accum):
            x, y, d = sampler.next()
            x, y = x.to(dev), y.to(dev)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                loss, _ = losses(m, x, y, None if d is None else d.to(dev), a.mtp, gen, a.head)
            (loss * (scale / accum)).backward()
        ps = [p for p in m.parameters() if p.grad is not None]
        for p in ps:
            p.grad.mul_(1.0 / scale)
        finite = bool(torch.stack([torch.isfinite(p.grad).all() for p in ps]).all())
        if finite:
            torch.nn.utils.clip_grad_norm_(ps, 1.0)
            opt.step(lr)
            good += 1
            if fp16 and good % 1000 == 0:
                scale *= 2
        else:
            scale, good = scale / 2, 0
        opt.zero_grad()
        if st % ev_every == 0 or st == steps:
            record(st)
        if time.time() - t0 > a.hours * 3600:
            print("time budget reached", flush=True)
            break
    if a.mode == "base":
        assert a.optim == "adamw", "the base run uses V8's optimizer"
        torch.save({"model": m.state_dict(), "adam": opt.state_by_name(), "step": step0 + st, "tokens": tok0 + st * tok_step,
                    "config": m.config.to_dict()}, out / "proxy.pt")
    print(json.dumps({"done": True, "final_val_ce": curve[-1]["val_ce"], "min": round((time.time() - t0) / 60, 1)}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
