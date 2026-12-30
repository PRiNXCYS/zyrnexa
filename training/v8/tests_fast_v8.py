"""Equality checks for the V8 speed paths (fast_v8.py) against the model's own maths. Plain PyTorch on CPU.

  python training/v8/tests_fast_v8.py        (or: python -m pytest training/v8/tests_fast_v8.py)

The XLA-only parts (SPMD sharding, the Pallas flash kernel) are checked by the CPU-XLA run in Kali and by the
TPU quality gate; here we check everything whose maths can be compared exactly on a laptop.
"""
from __future__ import annotations

import random
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "training" / "v8"), str(ROOT / "model" / "v8")]

import fast_v8  # noqa: E402
from model_v8 import PRESETS, ZyrnexaModelV8  # noqa: E402

TINY = replace(PRESETS["tiny"], vocab_size=96, context_length=32, window=32)


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-12))


def batch(b=4, t=32, v=96, seed=0, docs=True):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, v, (b, t), generator=g)
    tgt = torch.randint(0, v, (b, t), generator=g)
    tgt[torch.rand(b, t, generator=g) < 0.15] = -100                  # document ends / prompt tokens
    if docs:
        cuts = (torch.rand(b, t, generator=g) < 0.1).long()
        doc = torch.cumsum(cuts, 1) + 1000 * torch.arange(b)[:, None]   # big global ids, like the real data
    else:
        doc = torch.zeros(b, t, dtype=torch.long)
    return idx, tgt, doc


def hidden(m, idx, doc):
    t = idx.size(1)
    x = m.tok_emb(idx)
    cos, sin = m.rope_cos[:t], m.rope_sin[:t]
    local, glob = m.masks(t, idx.device, doc)
    for blk in m.blocks:
        x = blk(x, glob if blk.is_global else local, cos, sin)
    return x


def test_group_weights_is_mean_of_group_means():
    _, tgt, _ = batch(b=6, seed=1)
    nll = torch.rand(tgt.shape)
    for groups in (1, 2, 3, 6):
        w = fast_v8.group_weights(tgt, groups)
        got = float((w * nll).sum())
        means = []
        for gi in range(groups):
            rows = slice(gi * 6 // groups, (gi + 1) * 6 // groups)
            valid = tgt[rows] != -100
            means.append(float(nll[rows][valid].mean()))
        assert abs(got - sum(means) / groups) < 1e-6, (groups, got, means)


def test_head_ce_matches_autocast_reference():
    torch.manual_seed(0)
    b, t, d, v, zw = 3, 20, 16, 50, 1e-4
    h0 = torch.randn(b, t, d)
    w0 = torch.randn(v, d) * 0.3
    _, tgt, _ = batch(b=b, t=t, v=v, seed=2)
    wts = fast_v8.group_weights(tgt, 1)
    # reference = what autocast + F.cross_entropy do: bf16 matmul -> bf16 logits -> fp32 loss
    h1, w1 = h0.clone().requires_grad_(), w0.clone().requires_grad_()
    logits = F.linear(h1.to(torch.bfloat16), w1.to(torch.bfloat16)).float()
    nll = F.cross_entropy(logits.view(-1, v), tgt.view(-1), ignore_index=-100, reduction="none")
    lse = torch.logsumexp(logits.view(-1, v), -1)
    ref = (nll * wts.view(-1)).sum() + zw * (lse.pow(2) * wts.view(-1)).sum()
    ref.backward()
    for chunk in (1, 7, t):
        h2, w2 = h0.clone().requires_grad_(), w0.clone().requires_grad_()
        loss, ce, z = fast_v8.head_ce(h2, w2, tgt, wts, zw, chunk)
        loss.backward()
        assert abs(float(loss) - float(ref)) / float(ref) < 1e-6, (chunk, float(loss), float(ref))
        assert abs(float(ce + zw * z) - float(loss)) < 1e-6
        assert rel(h2.grad, h1.grad) < 5e-3, ("grad h", chunk, rel(h2.grad, h1.grad))
        assert rel(w2.grad, w1.grad) < 5e-3, ("grad W", chunk, rel(w2.grad, w1.grad))


def _model(seed=0):
    torch.manual_seed(seed)
    m = ZyrnexaModelV8(TINY)
    for mod in m.mtp:   # zero-init adapters would make the MTP path trivially equal; give them weights
        torch.nn.init.normal_(mod[1].weight, std=0.05)
    m.train()
    return m


def test_fused_losses_equal_model_forward():
    m = _model()
    idx, tgt, doc = batch(seed=3)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        _, ref = m(idx, tgt, doc)
    ref.backward()
    ref_parts = {k: float(v) for k, v in m.last_losses.items()}
    ref_grads = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
    m.zero_grad(set_to_none=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, parts = fast_v8.fused_losses(m, hidden(m, idx, doc), tgt, groups=1, chunk=8)
    loss.backward()
    assert abs(float(loss) - float(ref)) / float(ref) < 1e-4, (float(loss), float(ref))
    for k in ref_parts:
        assert abs(float(parts[k]) - ref_parts[k]) <= 1e-4 * max(1.0, abs(ref_parts[k])), (k, float(parts[k]), ref_parts[k])
    for n, p in m.named_parameters():
        if n in ref_grads:
            assert rel(p.grad, ref_grads[n]) < 2e-2, (n, rel(p.grad, ref_grads[n]))


def test_groups_equal_grad_accumulation():
    """16x4 (one draw per micro-batch, averaged) == 64x1 with --draw 16 (mean of per-draw means)."""
    m = _model(1)
    draws = [batch(b=2, seed=10 + i) for i in range(4)]
    for idx, tgt, doc in draws:   # the old way: one micro-batch per draw, loss / accum
        with torch.autocast("cpu", dtype=torch.bfloat16):
            _, l_i = m(idx, tgt, doc)
        (l_i / 4).backward()
    ref_grads = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
    ref_loss = 0.0
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        for idx, tgt, doc in draws:
            ref_loss += float(m(idx, tgt, doc)[1]) / 4
    m.zero_grad(set_to_none=True)
    idx, tgt, doc = (torch.cat(p, 0) for p in zip(*draws))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, _ = fast_v8.fused_losses(m, hidden(m, idx, doc), tgt, groups=4, chunk=16)
    loss.backward()
    assert abs(float(loss) - ref_loss) / ref_loss < 1e-3, (float(loss), ref_loss)
    for n, p in m.named_parameters():
        if n in ref_grads:
            assert rel(p.grad, ref_grads[n]) < 2e-2, (n, rel(p.grad, ref_grads[n]))


def test_block_forward_is_block_forward():
    m = _model(2)
    idx, _, doc = batch(seed=4)
    t = idx.size(1)
    x = torch.randn(idx.size(0), t, TINY.d_model)
    cos, sin = m.rope_cos[:t], m.rope_sin[:t]
    local, glob = m.masks(t, idx.device, doc)
    for blk in m.blocks:
        mask = glob if blk.is_global else local
        a = blk(x, mask, cos, sin)
        b = fast_v8.block_forward(blk, x, mask, None, cos, sin, fast_v8.sdpa_core)
        assert torch.equal(a, b), float((a - b).abs().max())


def test_segment_ids_give_the_model_masks():
    """What the flash kernel applies (causal + same segment) equals the model's masks when window >= ctx."""
    m = _model(3)
    _, _, doc = batch(b=3, seed=5)
    t = doc.size(1)
    local, glob = m.masks(t, doc.device, doc)
    seg = fast_v8.segment_ids(doc)
    assert seg.dtype == torch.int32 and int(seg.min()) == 0
    i = torch.arange(t)
    kernel = (i[:, None] >= i[None, :])[None, None] & (seg[:, :, None] == seg[:, None, :])[:, None]
    assert torch.equal(kernel, glob) and torch.equal(kernel, local)
    assert fast_v8.flash_matches_masks(TINY, t)
    assert not fast_v8.flash_matches_masks(replace(TINY, window=16), t)
    assert fast_v8.flash_matches_masks(replace(TINY, window=0), 10**6)
    real = PRESETS["1B"]                       # V8 as trained: window 1024, ctx 1024 -> the kernel is exact
    assert fast_v8.flash_matches_masks(real, 1024) and not fast_v8.flash_matches_masks(real, 2048)


class FakeSampler:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def next(self):
        a = torch.from_numpy(self.rng.integers(0, 1000, size=(2, 5)))
        return a, a + 1, a * 0 + int(self.rng.integers(0, 9))


def test_prefetcher_keeps_order_and_take_stacks_draws():
    direct, pre = FakeSampler(7), fast_v8.Prefetcher(FakeSampler(7), depth=3)
    for _ in range(20):
        for u, v in zip(direct.next(), pre.next()):
            assert torch.equal(u, v)
    d1, d2 = FakeSampler(8), FakeSampler(8)
    two = fast_v8.take(d1, 2)
    first, second = d2.next(), d2.next()
    for got, a, b in zip(two, first, second):
        assert torch.equal(got, torch.cat([a, b], 0))
    assert all(torch.equal(u, v) for u, v in zip(fast_v8.take(d1, 1), d2.next()))


def test_prefetcher_reports_errors():
    class Broken:
        def next(self):
            raise ValueError("disk gone")
    p = fast_v8.Prefetcher(Broken(), depth=2)
    try:
        p.next()
    except RuntimeError as e:
        assert "disk gone" in str(e)
    else:
        raise AssertionError("error was swallowed")


def test_emb_rows_lookup_equals_one_lookup():
    """--emb-rows: chunked embedding lookup = one lookup, forward and tok_emb gradient (incl. repeated tokens)."""
    sys.path.insert(0, str(ROOT / "training" / "v8"))
    import train_v8_tpu as T  # noqa: PLC0415  (module imports torch_xla only inside main/Sharded.__init__)
    m = _model(3)
    stub = type("S", (), {})()
    stub.m, stub.shard, stub.batch_spec = m, (lambda t, spec=None: t), (lambda t: t)
    stub.emb_shard = "rows"
    g = torch.Generator().manual_seed(5)
    idx = torch.randint(0, 8, (8, 32), generator=g)                  # few ids -> many repeats, like frequent tokens
    up = torch.randn(8, 32, m.config.d_model, generator=g)
    for rows in (0, 2, 4, 8, 3):                                       # 8 and 3 fall back to one lookup
        stub.emb_rows = rows
        m.zero_grad()
        x = T.Sharded.embed(stub, idx)
        (x * up).sum().backward()
        if rows == 0:
            x0, g0 = x.detach().clone(), m.tok_emb.weight.grad.clone()
        else:
            assert torch.equal(x.detach(), x0), rows
            r = rel(m.tok_emb.weight.grad, g0)
            assert r < 1e-6, (rows, r)



def test_emb_shard_cols_splits_only_the_table():
    """--emb-shard cols: the embedding table (and so its moments and gradient) is split by columns; the head, which
    has the same shape, and every other tensor keep the s1-s11 row split; the lookup itself is the plain one."""
    sys.path.insert(0, str(ROOT / "training" / "v8"))
    import train_v8_tpu as T  # noqa: PLC0415
    m = _model(3)
    stub = type("S", (), {})()
    stub.n, stub.m, stub.emb_param = 2, m, m.tok_emb.weight
    stub.shard, stub.batch_spec = (lambda t, spec=None: t), (lambda t: t)
    for mode, want in (("rows", ("fsdp", None)), ("cols", (None, "fsdp"))):
        stub.emb_shard = mode
        assert T.Sharded.spec(stub, m.tok_emb.weight) == want, mode
        assert T.Sharded.spec(stub, m.head.weight) == ("fsdp", None), mode          # same shape, still rows
        assert T.Sharded.spec(stub, m.tok_emb.weight.detach().clone()) == ("fsdp", None), mode   # identity, not shape
    stub.emb_rows = 4; stub.emb_shard = "cols"
    idx = torch.randint(0, 8, (8, 16), generator=torch.Generator().manual_seed(1))
    assert torch.equal(T.Sharded.embed(stub, idx), m.tok_emb(idx))                # cols ignores --emb-rows


if __name__ == "__main__":
    random.seed(0)
    fails = 0
    for name, fn in sorted((k, v) for k, v in globals().items() if k.startswith("test_")):
        try:
            fn()
            print(f"PASS {name}")
        except Exception as e:  # noqa: BLE001
            fails += 1
            print(f"FAIL {name}: {e!r}")
    print(f"{fails} failed" if fails else "all passed")
    raise SystemExit(1 if fails else 0)


def test_mtp_stride_is_unbiased_and_stride1_exact():
    m = _model()
    idx, tgt, doc = batch(b=4, t=64, seed=5)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        h = hidden(m, idx, doc)
        full, pf = fast_v8.fused_losses(m, h, tgt, groups=1, chunk=8)
        one, p1 = fast_v8.fused_losses(m, h, tgt, groups=1, chunk=8, mtp_stride=1)
        assert float(one) == float(full) and float(p1["mtp"]) == float(pf["mtp"])
        torch.manual_seed(0)
        draws = [float(fast_v8.fused_losses(m, h, tgt, groups=1, chunk=8, mtp_stride=4)[1]["mtp"]) for _ in range(300)]
    mean = sum(draws) / len(draws)
    assert abs(mean - float(pf["mtp"])) / float(pf["mtp"]) < 0.01, (mean, float(pf["mtp"]))
    xk, tk = fast_v8.mtp_slice(h, tgt, 2, 4)
    assert xk.shape[1] == tk.shape[1] == (64 - 2) // 4
