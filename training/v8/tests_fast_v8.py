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


def test_emb_bwd_rep_and_chunk_equal_autograd():
    """--emb-bwd rep|chunk (fast_v8.EmbLookup): same lookup, and the same tok_emb gradient as autograd's scatter-add
    (float32 sums, so equal to rounding), with many repeated ids, for every chunk size incl. one not dividing the
    batch; the sharding hooks get called; nothing else in the model gets a gradient from the lookup."""
    sys.path.insert(0, str(ROOT / "training" / "v8"))
    import train_v8_tpu as T  # noqa: PLC0415
    m = _model(3)
    calls = {"shard": 0, "rows": 0, "barrier": 0}

    def shard(t, spec=None):
        calls["shard"] += 1
        return t

    def rows(t):
        calls["rows"] += 1
        return t

    stub = type("S", (), {})()
    stub.m, stub.shard, stub.batch_spec, stub.emb_shard = m, shard, rows, "rows"
    stub.spec = lambda t: ("fsdp", None)
    stub.barrier = lambda ts: calls.__setitem__("barrier", calls["barrier"] + 1)
    g = torch.Generator().manual_seed(7)
    idx = torch.randint(0, 6, (8, 24), generator=g)                  # 6 ids over 192 positions: heavy repeats
    up = torch.randn(8, 24, m.config.d_model, generator=g)
    stub.emb_bwd, stub.emb_rows = "auto", 0
    m.zero_grad()
    x0 = T.Sharded.embed(stub, idx)
    (x0 * up).sum().backward()
    g0 = m.tok_emb.weight.grad.clone()
    for mode, r in (("rep", 0), ("chunk", 2), ("chunk", 3), ("chunk", 8), ("chunk", 0), ("rep", 4)):
        stub.emb_bwd, stub.emb_rows = mode, r
        m.zero_grad()
        x = T.Sharded.embed(stub, idx)
        assert torch.equal(x.detach(), x0.detach()), (mode, r)
        (x * up).sum().backward()
        d = rel(m.tok_emb.weight.grad, g0)
        assert d < 1e-6, (mode, r, d)
        assert m.tok_emb.weight.grad.dtype == m.tok_emb.weight.dtype
        assert all(p.grad is None for n, p in m.named_parameters() if n != "tok_emb.weight"), mode
    assert calls["barrier"] > 0 and calls["shard"] > 0 and calls["rows"] > 0, calls
    try:
        T.fast_v8.emb_lookup(m.tok_emb.weight, idx, "nope").sum().backward()
        raise AssertionError("unknown mode accepted")
    except ValueError:
        pass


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


# ---------------------------------------------------------------- scan over layers
def _scan_setup(seed=0):
    torch.manual_seed(seed)
    cfg = replace(TINY, dropout=0.0)
    m = ZyrnexaModelV8(cfg).train()
    b, t = 2, cfg.context_length
    x = torch.randn(b, t, cfg.d_model, requires_grad=True)
    docs = torch.tensor([[0] * (t // 2) + [1] * (t - t // 2), [3] * t])
    cos, sin = m.rope_cos[:t], m.rope_sin[:t]
    return m, cfg, x, docs, cos, sin


def _loop_scan(fn, init, xs, partition_fn=None, is_fn_pure=None):
    """reference scan: a Python loop over the leading dim of xs (torch_xla's scan has these semantics)"""
    from torch.utils._pytree import tree_map
    n = len(next(iter(xs[0].values())))
    carry = init
    for i in range(n):
        carry, _ = fn(carry, tree_map(lambda v: v[i], xs))
    return carry, None


def _grads(out, m, x):
    loss = (out.float() ** 2).mean()
    ps = [p for b in m.blocks for p in b.parameters()]
    return torch.autograd.grad(loss, [x] + ps)


def test_layer_scan_equals_the_block_loop():
    m, cfg, x, docs, cos, sin = _scan_setup()
    assert fast_v8.blocks_uniform(cfg, cfg.context_length) and not fast_v8.blocks_uniform(replace(cfg, window=8), 32)
    _, glob = m.masks(x.size(1), x.device, docs)
    ref = x
    for blk in m.blocks:
        ref = fast_v8.block_forward(blk, ref, glob, None, cos, sin, core=fast_v8.sdpa_core)
    sc = fast_v8.LayerScan(m, fast_v8.sdpa_core, "mincut", scan_fn=_loop_scan)
    seen = []
    out = sc(m.blocks, x, docs, cos, sin, spec=lambda st, p: seen.append((tuple(st.shape), tuple(p.shape))))
    assert rel(out, ref) < 1e-6, rel(out, ref)
    assert len(seen) == len(sc.names) and all(s[0] == len(m.blocks) and s[1:] == q for s, q in seen)
    for a, b_ in zip(_grads(out, m, x), _grads(ref, m, x)):
        assert rel(a, b_) < 1e-5, rel(a, b_)


def test_layer_scan_body_traces_with_aot_partitioners():
    """what torch_xla's scan does with the body: AOTAutograd traces it once and partitions fwd / bwd. Chaining the
    compiled body over the layers must give the plain loop's outputs and gradients, for both partitioners."""
    from functorch.compile import aot_function, default_partition, min_cut_rematerialization_partition, nop
    for part in (default_partition, min_cut_rematerialization_partition):
        m, cfg, x, docs, cos, sin = _scan_setup(1)
        sc = fast_v8.LayerScan(m, fast_v8.sdpa_core, "mincut", scan_fn=_loop_scan)
        compiled = aot_function(sc.body, fw_compiler=nop, bw_compiler=nop, partition_fn=part)
        sc_aot = fast_v8.LayerScan(m, fast_v8.sdpa_core, "mincut", scan_fn=_loop_scan)
        sc_aot.body = compiled
        out = sc_aot(m.blocks, x, docs, cos, sin)
        ref = sc(m.blocks, x, docs, cos, sin)
        assert rel(out, ref) < 1e-5, (part.__name__, rel(out, ref))
        for a, b_ in zip(_grads(out, m, x), _grads(ref, m, x)):
            assert rel(a, b_) < 1e-4, (part.__name__, rel(a, b_))


def test_apply_mix_moves_topic_shares_and_all_ones_change_nothing():
    w = {"a1": 1.0, "a2": 0.5, "b": 1.0, "c": 2.0}
    sizes = {"a1": 100, "a2": 300, "b": 200, "c": 50}
    topics = {"a1": "py", "a2": "py", "b": "wiki", "c": "docs"}
    same, info = fast_v8.apply_mix(w, sizes, topics, {"multipliers": {"py": 1.0, "wiki": 1.0}})
    assert same == w and info["share_before"] == info["share_after"]
    new, info = fast_v8.apply_mix(w, sizes, topics, {"session": 13, "multipliers": {"py": 1.25, "docs": 0.8, "nope": 2.0}})
    assert new == {"a1": 1.25, "a2": 0.625, "b": 1.0, "c": 1.6} and info["unknown_topics"] == ["nope"]
    tot0, tot1 = 100 + 150 + 200 + 100, 125 + 187.5 + 200 + 80
    assert abs(info["share_before"]["py"] - 250 / tot0) < 1e-6 and abs(info["share_after"]["py"] - 312.5 / tot1) < 1e-6
    assert abs(sum(info["share_after"].values()) - 1.0) < 1e-5 and info["session_mix"] == 13
    for bad in ({"py": 0.0}, {"py": float("nan")}, {"py": 11.0}, {"py": "2"}):
        try:
            fast_v8.apply_mix(w, sizes, topics, {"multipliers": bad})
            raise AssertionError(f"accepted {bad}")
        except ValueError:
            pass


def test_apply_hq_share_hits_the_share_and_keeps_relative_weights():
    w = {"code_python": 1.0, "enwiki": 1.0, "owasp": 2.0, "finemath4_0": 1.0, "finemath4_1": 1.0, "cosmo2_0": 0.5}
    sizes = {"code_python": 700, "enwiki": 200, "owasp": 50, "finemath4_0": 300, "finemath4_1": 300, "cosmo2_0": 400}
    for share in (0.25, 0.5, 0.75):
        new, info = fast_v8.apply_hq_share(w, sizes, ["finemath4_", "fwedu4_", "cosmo2_"], share)
        hq = sum(sizes[n] * new[n] for n in ("finemath4_0", "finemath4_1", "cosmo2_0"))
        tot = sum(sizes[n] * new[n] for n in new)
        assert abs(hq / tot - share) < 1e-9 and abs(info["share_after"] - share) < 1e-6 and info["applied"]
        assert new["code_python"] == 1.0 and new["enwiki"] == 1.0 and new["owasp"] == 2.0      # others untouched
        assert abs(new["cosmo2_0"] / new["finemath4_0"] - 0.5) < 1e-12                        # inside the group too
    same, info = fast_v8.apply_hq_share({"a": 1.0}, {"a": 10}, ["finemath4_"], 0.5)          # no hq data: unchanged
    assert same == {"a": 1.0} and not info["applied"]
    for bad in (0.0, 1.0, -0.1, 1.5):
        try:
            fast_v8.apply_hq_share(w, sizes, ["finemath4_"], bad)
            raise AssertionError(f"accepted share {bad}")
        except ValueError:
            pass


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
