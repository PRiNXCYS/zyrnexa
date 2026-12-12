"""
ZYRNEXA V5 - training script with modern scaling features:
  * RoPE, RMSNorm, SwiGLU architecture support
  * Gradient accumulation (--grad-accum)
  * Gradient checkpointing (--grad-checkpoint)
  * bf16 / fp16 AMP mixed precision
  * torch.compile support (--compile)
  * Fallback to V4 data/tokenizer if V5 data is not yet generated
  * GPU memory logging
  * Resumable from latest.pt with atomic saves
"""

from __future__ import annotations

import argparse
import contextlib
import os
import hashlib
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "model" / "v5"))
sys.path.insert(0, str(PROJECT_ROOT / "tokenizer" / "v5"))
sys.path.insert(0, str(PROJECT_ROOT / "tokenizer" / "v4"))

from model_v5 import PRESETS, ZyrnexaConfigV5, ZyrnexaModelV5  # noqa: E402

# ZX_DATA_VERSION=v6 -> data/v6 (or $ZX_DATA_DIR) + tokenizer v6 (32k, FIM tokens)
DATA_VERSION = os.environ.get("ZX_DATA_VERSION", "v5")
FIM_IDS = None  # (prefix, middle, suffix) token ids when the tokenizer has them
if DATA_VERSION == "v6":
    sys.path.insert(0, str(PROJECT_ROOT / "tokenizer" / "v6"))
    from tokenizer_v6 import (TOKENIZER_PATH, ZyrnexaTokenizerV6 as ZyrnexaTokenizer, file_sha256,  # noqa: E402
                              FIM_PREFIX, FIM_MIDDLE, FIM_SUFFIX)
    FIM_IDS = (FIM_PREFIX, FIM_MIDDLE, FIM_SUFFIX)
else:
  try:
    from tokenizer_v5 import TOKENIZER_PATH, ZyrnexaTokenizerV5 as ZyrnexaTokenizer, file_sha256  # noqa: E402
  except ImportError:
    from tokenizer_v4 import TOKENIZER_PATH, ZyrnexaTokenizerV4 as ZyrnexaTokenizer, file_sha256  # noqa: E402

# Use data/v5 if present, else fallback to data/v4
DATA_DIR = PROJECT_ROOT / "data" / "v5"
if DATA_VERSION == "v6":
    DATA_DIR = Path(os.environ.get("ZX_DATA_DIR", PROJECT_ROOT / "data" / "v6"))
elif not (DATA_DIR / "manifest_v5.json").exists() and (PROJECT_ROOT / "data" / "v4" / "manifest_v4.json").exists():
    DATA_DIR = PROJECT_ROOT / "data" / "v4"

DEFAULT_EPOCHS = {"simplewiki": 1.0}
SAMPLE_PROMPTS = ["The internet is", "def read_file(path):\n"]


class TokenSource:
    def __init__(self, split: str, name: str, base: Path | None = None, file: str | None = None) -> None:
        self.name = name
        base, file = base or DATA_DIR, file or name
        self.tokens = np.memmap(base / split / f"{file}.bin", dtype=np.uint16, mode="r")
        self.offsets = np.load(base / split / f"{file}.idx.npy")

    def __len__(self) -> int:
        return int(self.tokens.size)

    def long_table(self, ctx: int):
        """Docs with >= ctx+1 tokens: (doc starts, cumulative valid-start counts, long-token fraction). Cached per ctx."""
        cache = self.__dict__.setdefault("_long", {})
        if ctx not in cache:
            off = self.offsets.astype(np.int64)
            lens = np.diff(np.append(off, len(self)))
            keep = lens >= ctx + 1
            starts_per_doc = lens[keep] - ctx          # window [s, s+ctx] stays inside the doc
            cache[ctx] = (off[keep], np.cumsum(starts_per_doc), float(lens[keep].sum()) / max(len(self), 1))
        return cache[ctx]

    def aligned_start(self, ctx: int, rng) -> int:
        """Uniform start among all windows that fit inside ONE long document."""
        doc_start, cum, _ = self.long_table(ctx)
        k = int(rng.integers(0, int(cum[-1])))
        i = int(np.searchsorted(cum, k, side="right"))
        return int(doc_start[i]) + k - (int(cum[i - 1]) if i else 0)

    def window(self, start: int, ctx: int):
        """x, y, doc_ids for tokens[start : start+ctx+1]."""
        chunk = torch.from_numpy(self.tokens[start:start + ctx + 1].astype(np.int64))
        docs = np.searchsorted(self.offsets, np.arange(start, start + ctx + 1), side="right") - 1
        docs = torch.from_numpy(docs.astype(np.int64))
        x, y = chunk[:-1], chunk[1:].clone()
        y[docs[1:] != docs[:-1]] = -100  # target belongs to another document
        return x, y, docs[:-1]

    def window_fim(self, start: int, ctx: int, rng, fim_ids):
        """Fill-in-the-middle (PSM) on ctx-2 tokens of ONE document:
        <prefix_tok> A <suffix_tok> C <middle_tok> B  -> exactly ctx+1 tokens.
        Falls back to a normal window if the span crosses a document border."""
        n = ctx - 2
        docs = np.searchsorted(self.offsets, [start, start + n - 1], side="right") - 1
        if docs[0] != docs[1]:
            return self.window(start, ctx)
        t = self.tokens[start:start + n].astype(np.int64)
        i, j = sorted(int(v) for v in rng.integers(0, n + 1, size=2))
        p, m, s = fim_ids
        seq = np.concatenate([[p], t[:i], [s], t[j:], [m], t[i:j]])
        chunk = torch.from_numpy(seq)
        x, y = chunk[:-1], chunk[1:].clone()
        return x, y, torch.full((ctx,), int(docs[0]), dtype=torch.int64)


NO_DOC_MASK = False   # set from --no-doc-mask: attention may cross documents (GPT-2/3 style); targets stay masked
DOC_ALIGNED = False   # set from --doc-aligned: long-doc batches stay inside one doc (fast path, no cross-doc attention)


@torch.no_grad()
def _newton_schulz5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Approximately orthogonalise a matrix (Muon). Quintic iteration, as in modded-nanoGPT."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.float()
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        m = x @ x.T
        x = a * x + (b * m + c * (m @ m)) @ x
    return x.T if transposed else x


class MuonWithAdam(torch.optim.Optimizer):
    """Muon (momentum + orthogonalised update) for groups with use_muon=True, AdamW for the rest.
    One optimizer object, so checkpoints / resume / GradScaler work unchanged."""

    def __init__(self, groups, lr=3e-4, betas=(0.9, 0.95), eps=1e-8, momentum=0.95, ns_steps=5):
        super().__init__(groups, dict(lr=lr, betas=betas, eps=eps, weight_decay=0.0, use_muon=False,
                                      momentum=momentum, ns_steps=ns_steps, lr_scale=1.0))

    @torch.no_grad()
    def step(self, closure=None):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if g["use_muon"]:
                    buf = st.setdefault("momentum_buffer", torch.zeros_like(p))
                    buf.mul_(g["momentum"]).add_(p.grad)
                    upd = p.grad.add(buf, alpha=g["momentum"])           # Nesterov
                    upd = _newton_schulz5(upd, g["ns_steps"]).to(p.dtype)
                    upd *= max(1.0, p.size(0) / p.size(1)) ** 0.5
                    if g["weight_decay"]:
                        p.mul_(1 - g["lr"] * g["weight_decay"])
                    p.add_(upd, alpha=-g["lr"])
                else:
                    if not st:
                        st["step"] = torch.zeros((), dtype=torch.float32)
                        st["exp_avg"] = torch.zeros_like(p)
                        st["exp_avg_sq"] = torch.zeros_like(p)
                    st["step"] += 1
                    b1, b2 = g["betas"]
                    st["exp_avg"].mul_(b1).add_(p.grad, alpha=1 - b1)
                    st["exp_avg_sq"].mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                    t = st["step"].item()
                    denom = (st["exp_avg_sq"] / (1 - b2 ** t)).sqrt_().add_(g["eps"])
                    if g["weight_decay"]:
                        p.mul_(1 - g["lr"] * g["weight_decay"])
                    p.addcdiv_(st["exp_avg"], denom, value=-g["lr"] / (1 - b1 ** t))
        return None


def make_batch(windows) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    xs, ys, ds = zip(*windows)
    doc_ids = torch.stack(ds)
    # Most random windows stay within a single document. In that case, the
    # ordinary causal SDPA path is equivalent and avoids constructing a dense
    # per-example document mask. Keep the mask for any batch that crosses docs.
    if NO_DOC_MASK or bool(torch.all(doc_ids == doc_ids[:, :1])):
        doc_ids = None
    return torch.stack(xs), torch.stack(ys), doc_ids


class Sampler:
    def __init__(self, sources: dict[str, TokenSource], epochs: dict[str, float],
                 ctx: int, batch: int, seed: int, fim_rate: float = 0.0) -> None:
        self.sources, self.ctx, self.batch = sources, ctx, batch
        self.fim_rate = fim_rate if FIM_IDS else 0.0
        self.names = list(sources)
        w = np.array([len(sources[n]) * epochs[n] for n in self.names], dtype=np.float64)
        self.probs = w / w.sum()
        self.rng = np.random.default_rng(seed)

    def next(self):
        aligned = False
        probs = self.probs
        if DOC_ALIGNED:
            # Whole micro-batch is either "long-doc" (every window inside one doc -> fast causal path)
            # or "mixed" (random windows, doc mask). Chosen by token share, so the data mix is unchanged.
            lf = np.array([self.sources[n].long_table(self.ctx)[2] for n in self.names])
            p_long = float((self.probs * lf).sum())
            aligned = self.rng.random() < p_long
            w = self.probs * (lf if aligned else 1 - lf)
            probs = w / w.sum() if w.sum() > 0 else self.probs
        picks = self.rng.choice(len(self.names), size=self.batch, p=probs)
        windows = []
        for p in picks:
            src = self.sources[self.names[p]]
            start = src.aligned_start(self.ctx, self.rng) if aligned else int(self.rng.integers(0, len(src) - self.ctx - 1))
            if self.fim_rate > 0 and src.name.startswith("code_") and self.rng.random() < self.fim_rate:
                windows.append(src.window_fim(start, self.ctx, self.rng, FIM_IDS))
            else:
                windows.append(src.window(start, self.ctx))
        return make_batch(windows)


def fixed_val_batches(sources: dict[str, TokenSource], ctx: int, batch: int, n_batches: int):
    out = {}
    for name, src in sources.items():
        n_windows = min(batch * n_batches, (len(src) - 1) // ctx)
        starts = np.linspace(0, len(src) - ctx - 1, n_windows).astype(np.int64)
        wins = [src.window(int(s), ctx) for s in starts]
        out[name] = [make_batch(wins[i:i + batch]) for i in range(0, len(wins), batch)]
    return out


SCHEDULE = "cosine"   # set from --schedule; "wsd" = warmup, then constant (the anneal phase decays it)


def lr_at(step: int, max_steps: int, peak: float, warmup: int, min_ratio: float) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    if SCHEDULE == "wsd":
        return peak
    progress = min(1.0, (step - warmup) / max(1, max_steps - warmup))
    return peak * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


@torch.no_grad()
@torch.no_grad()
def evaluate(model, val_batches, byte_len: torch.Tensor, device, amp_dtype: torch.dtype | None) -> dict:
    """Static shapes only (no boolean indexing) and one host sync per source, so it is cheap on TPU/XLA too."""
    model.eval()
    result = {}
    use_amp = amp_dtype is not None
    byte_len = byte_len.to(device)
    for name, batches in val_batches.items():
        nats = tokens = nbytes = None
        for x, y, d in batches:
            x, y = x.to(device), y.to(device)
            d = d.to(device) if d is not None else None
            with torch.autocast(device_type=device.type, dtype=amp_dtype or torch.float16, enabled=use_amp):
                logits, _ = model(x, doc_ids=d)
            logits = logits.float()
            mask = (y != -100)
            loss = torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1),
                                                     ignore_index=-100, reduction="sum")
            nb = (byte_len[y.clamp(min=0)] * mask).sum()
            nt = mask.sum()
            nats, tokens, nbytes = (loss, nt, nb) if nats is None else (nats + loss, tokens + nt, nbytes + nb)
        nats, tokens, nbytes = (float(nats), float(tokens), float(nbytes)) if nats is not None else (0.0, 0.0, 0.0)
        result[name] = {"loss": nats / max(tokens, 1), "bpb": nats / math.log(2) / max(nbytes, 1)}
    result["mean_loss"] = float(np.mean([v["loss"] for k, v in result.items() if k != "mean_loss"]))
    model.train()
    return result


def get_raw_model(m):
    """Unwrap DataParallel / DistributedDataParallel / torch.compile wrappers."""
    while hasattr(m, "module") or hasattr(m, "_orig_mod"):
        m = m.module if hasattr(m, "module") else m._orig_mod
    return m


# Config fields that may legitimately change between sessions of one run.
RESUMABLE_CONFIG_CHANGES = {"gradient_checkpointing"}


def sample_text(model, tok, prompt: str, n: int = 40) -> str:
    raw_m = get_raw_model(model)
    bos_id = getattr(tok, "bos_id", 2)
    device = next(raw_m.parameters()).device
    ids = torch.tensor([[bos_id] + tok.encode(prompt)], device=device)
    out = raw_m.generate(ids, max_new_tokens=n, temperature=0.8, top_k=40)
    return tok.decode(out[0].tolist())


def to_cpu(obj):
    """Recursively move tensors to CPU (XLA checkpoints must not hold device tensors)."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_cpu(v) for v in obj)
    return obj


def atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(to_cpu(obj), tmp)
    tmp.replace(path)


def log_entry(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description="Train ZYRNEXA V5")
    ap.add_argument("--preset", default="125M", choices=list(PRESETS))
    ap.add_argument("--out", default="checkpoints/v5")
    ap.add_argument("--max-tokens", type=float, default=500e6, help="total training tokens (all GPUs)")
    ap.add_argument("--batch", type=int, default=8, help="sequences per micro-step PER PROCESS")
    ap.add_argument("--grad-accum", type=int, default=4, help="gradient accumulation steps")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--tech-epochs", type=float, default=4.0, help="sampling weight of non-simplewiki sources")
    ap.add_argument("--fim-rate", type=float, default=0.0,
                    help="fraction of code_* windows turned into fill-in-the-middle (v6 tokenizer only)")
    ap.add_argument("--max-repeats", type=float, default=4.0,
                    help="abort if any source would be seen more than this many times (<=0 disables)")
    ap.add_argument("--patience", type=int, default=4,
                    help="stop after this many evals without val improvement (0 disables)")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--eval-batches", type=int, default=4)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--stop-after-step", type=int, default=0,
                    help="save latest.pt and exit at this step (testing / planned session end)")
    ap.add_argument("--stop-after-seconds", type=float, default=0,
                    help="save latest.pt and exit once this many seconds of training have passed (session time budget)")
    ap.add_argument("--anneal-start-step", type=int, default=0,
                    help="from this step: LR decays linearly to 0 by max_steps and the sampling mix is re-weighted")
    ap.add_argument("--anneal-boost", default="",
                    help="comma list prefix=multiplier applied to source sampling weights in the anneal phase, "
                         "e.g. code_=1.5,owasp=1.5,simplewiki=0.5")
    ap.add_argument("--init-from", default="", help="start a NEW run from these weights (e.g. a grown V7 model); "
                    "ignored when latest.pt exists (resume wins)")
    ap.add_argument("--extra-data-dirs", default="", help="comma list of extra prepared data dirs (each with "
                    "manifest_v6.json); their sources join the mix as name@<dirname>")
    ap.add_argument("--schedule", default="cosine", choices=["cosine", "wsd"])
    ap.add_argument("--ctx-switch-step", type=int, default=0, help="from this step train on --ctx2-token windows "
                    "with half the micro-batch (same tokens per step)")
    ap.add_argument("--ctx2", type=int, default=2048)
    ap.add_argument("--doc-aligned", action="store_true", help="long-doc micro-batches start inside one document "
                    "(fast causal path, no cross-doc attention); short-doc batches keep the doc mask")
    ap.add_argument("--no-doc-mask", action="store_true", help="let attention cross documents (fast causal "
                    "path); cross-document targets are still not trained on")
    ap.add_argument("--fused-adamw", action="store_true")
    ap.add_argument("--optimizer", default="adamw", choices=["adamw", "muon"])
    ap.add_argument("--muon-lr", type=float, default=0.02, help="Muon learning rate (scaled by the same schedule)")
    ap.add_argument("--n-layers", type=int, default=0, help="override the preset's layer count (tests, growth)")
    ap.add_argument("--no-samples", action="store_true", help="skip text samples at eval (faster tests)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "xla"],
                    help="xla = TPU: one process per TPU core (torch_xla.launch), bf16, gradients all-reduced")
    ap.add_argument("--ctx", type=int, default=0, help="context length override (0 = preset)")
    ap.add_argument("--grad-checkpoint", action="store_true", help="enable gradient checkpointing")
    ap.add_argument("--compile", action="store_true", help="use torch.compile")
    ap.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    args = ap.parse_args()

    # ---- distributed setup (torchrun sets WORLD_SIZE / RANK / LOCAL_RANK; XLA uses its own runtime) ----
    xla = args.device == "xla"
    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1 and not xla
    want_cuda = args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
    if xla:
        import torch_xla
        import torch_xla.core.xla_model as xm
        import torch_xla.runtime as xr
        import torch_xla.debug.metrics as met
        rank, world, local_rank = xr.global_ordinal(), xr.world_size(), xr.local_ordinal()
    elif ddp:
        dist.init_process_group("nccl" if want_cuda else "gloo")
        rank, world, local_rank = dist.get_rank(), dist.get_world_size(), int(os.environ["LOCAL_RANK"])
    else:
        rank, world, local_rank = 0, 1, 0
    master = rank == 0

    def log(*a, **k):
        if master:
            print(*a, **k, flush=True)

    torch.set_num_threads(args.threads)
    global SCHEDULE, NO_DOC_MASK, DOC_ALIGNED
    SCHEDULE = args.schedule
    NO_DOC_MASK = args.no_doc_mask
    DOC_ALIGNED = args.doc_aligned
    out = (PROJECT_ROOT / args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    latest, best, log_path = out / "latest.pt", out / "best.pt", out / "train_log.jsonl"

    manifest_file = DATA_DIR / ("manifest_v6.json" if DATA_VERSION == "v6" else "manifest_v5.json")
    if not manifest_file.exists() and DATA_VERSION != "v6":
        manifest_file = DATA_DIR / "manifest_v4.json"

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    tok = ZyrnexaTokenizer.load()
    tok_sha = file_sha256(TOKENIZER_PATH)
    byte_len = torch.tensor([len(tok.id_to_bytes.get(i, b"")) for i in range(tok.vocab_size)], dtype=torch.float64)

    names = list(manifest["sources"])
    train_src = {n: TokenSource("train", n) for n in names}
    val_src = {n: TokenSource("validation", n) for n in names}
    # v6 manifests carry a per-source sampling weight; older ones use the hard-coded defaults
    epochs = {n: float(manifest["sources"][n].get("weight", DEFAULT_EPOCHS.get(n, args.tech_epochs))) for n in names}
    for extra in [Path(d) for d in args.extra_data_dirs.split(",") if d.strip()]:
        em = json.loads((extra / "manifest_v6.json").read_text(encoding="utf-8"))
        if em.get("tokenizer_sha256") not in (None, tok_sha):
            raise SystemExit(f"{extra}: prepared with a different tokenizer")
        tag = extra.name
        for n, meta in em["sources"].items():
            if not meta.get("train", {}).get("tokens"):
                continue
            key = f"{n}@{tag}"
            train_src[key] = TokenSource("train", key, extra, n)
            val_src[key] = TokenSource("validation", key, extra, n)
            epochs[key] = float(meta.get("weight", 1.0))
        log(f"extra data dir {extra}: {len(em['sources'])} sources added")
    names = list(train_src)
    if args.fim_rate > 0 and not FIM_IDS:
        raise SystemExit("--fim-rate needs the v6 tokenizer (ZX_DATA_VERSION=v6)")

    cfg: ZyrnexaConfigV5 = PRESETS[args.preset]
    if args.ctx > 0:
        cfg = replace(cfg, context_length=args.ctx)
    if args.n_layers > 0:
        cfg = replace(cfg, n_layers=args.n_layers)
    if args.grad_checkpoint:
        cfg = replace(cfg, gradient_checkpointing=True)
    cfg = replace(cfg, vocab_size=tok.vocab_size)

    if xla:
        device = torch_xla.device()
    elif want_cuda:
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")

    # Select precision
    amp_dtype = None
    if xla:
        amp_dtype = None if args.precision == "fp32" else torch.bfloat16
    elif want_cuda:
        cap = torch.cuda.get_device_capability()
        is_native_bf16 = cap[0] >= 8  # Ampere (sm_80+) or newer has native hardware bf16
        if args.precision == "bf16" or (args.precision == "auto" and is_native_bf16):
            amp_dtype = torch.bfloat16
        elif args.precision in ("fp16", "auto"):
            amp_dtype = torch.float16

    use_scaler = (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    byte_len = byte_len.to(device)

    prec_str = str(amp_dtype).replace("torch.", "") if amp_dtype else "fp32"
    dev_name = "TPU (XLA)" if xla else torch.cuda.get_device_name(local_rank) if want_cuda else "CPU"
    log(f"Device: {dev_name} x{world} ({'DDP' if ddp else 'single process'}) | Precision: {prec_str} | "
        f"Grad Checkpoint: {cfg.gradient_checkpointing}")

    torch.manual_seed(args.seed)
    raw_model = ZyrnexaModelV5(cfg).to(device)

    decay = [p for p in raw_model.parameters() if p.dim() >= 2]
    no_decay = [p for p in raw_model.parameters() if p.dim() < 2]
    if args.optimizer == "muon":
        # Muon for the 2-D weight matrices inside the blocks; AdamW for embeddings/head (tied), norms
        named = list(raw_model.named_parameters())
        muon_p = [p for n, p in named if p.dim() == 2 and n.startswith("blocks.")]
        adam_2d = [p for n, p in named if p.dim() == 2 and not n.startswith("blocks.")]
        adam_1d = [p for n, p in named if p.dim() < 2]
        opt = MuonWithAdam([
            {"params": muon_p, "use_muon": True, "lr": args.muon_lr, "lr_scale": args.muon_lr / args.lr, "weight_decay": 0.0},
            {"params": adam_2d, "weight_decay": args.weight_decay},
            {"params": adam_1d, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.95))
    else:
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                                 {"params": no_decay, "weight_decay": 0.0}],
                                lr=args.lr, betas=(0.9, 0.95), **({"fused": True} if args.fused_adamw and want_cuda else {}))

    sampler = Sampler(train_src, epochs, cfg.context_length, args.batch, args.seed, args.fim_rate)
    if world > 1:  # every rank must draw different windows
        sampler.rng = np.random.default_rng([args.seed, rank])
    effective_tokens_per_step = args.batch * cfg.context_length * args.grad_accum * world
    max_steps = math.ceil(args.max_tokens / effective_tokens_per_step)
    step, best_val, bad_evals = 0, float("inf"), 0

    # ---- repeat guard: the V5 overfitting came from ~30x repeats of tech data ----
    repeats = {n: args.max_tokens * sampler.probs[i] / max(len(train_src[n]), 1) for i, n in enumerate(sampler.names)}
    log("Planned passes over each source: " + ", ".join(f"{n} {r:.2f}x" for n, r in repeats.items()))
    worst = max(repeats, key=repeats.get)
    if args.max_repeats > 0 and repeats[worst] > args.max_repeats:
        raise SystemExit(f"Refusing to train: {worst} would be repeated {repeats[worst]:.1f}x "
                         f"(> --max-repeats {args.max_repeats}). Add data or lower --max-tokens.")

    # ---- resume: always load into the UNWRAPPED model, before any wrapper ----
    if latest.exists():
        ck = torch.load(latest, map_location="cpu", weights_only=True)
        if ck.get("tokenizer_sha256") not in (None, tok_sha):
            raise SystemExit(f"Resume failed: {latest} was trained with a different tokenizer")
        old_cfg, new_cfg = dict(ck["config"]), cfg.to_dict()
        diff = {k for k in set(old_cfg) | set(new_cfg) if old_cfg.get(k) != new_cfg.get(k)} - RESUMABLE_CONFIG_CHANGES
        if diff:
            raise SystemExit(f"Resume failed: model config differs in {sorted(diff)}")
        missing, unexpected = raw_model.load_state_dict(ck["model"], strict=False)
        if missing or unexpected:
            raise SystemExit(f"Resume failed: missing={list(missing)[:5]} unexpected={list(unexpected)[:5]}")
        opt.load_state_dict(ck["optimizer"])
        if use_scaler and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        step, best_val = ck["step"], ck["best_val"]
        bad_evals = ck.get("bad_evals", 0)
        if sorted(ck.get("val_sources", [])) != sorted(val_src):
            # the validation mix changed (e.g. new languages joined): the old best mean loss is not comparable
            log(f"Validation sources changed ({len(ck.get('val_sources', []))} -> {len(val_src)}): best val {best_val:.4f} reset")
            best_val, bad_evals = float("inf"), 0
        if world == 1 and ck.get("world", 1) == 1:
            sampler.rng.bit_generator.state = ck["sampler_rng"]
        else:
            sampler.rng = np.random.default_rng([args.seed, rank, step])
        torch.set_rng_state(ck["torch_rng"])
        log(f"Resumed from {latest} at step {step}: {len(ck['model'])} weight tensors loaded, best val {best_val:.4f}")
        del ck
    elif args.init_from:
        ck = torch.load(args.init_from, map_location="cpu", weights_only=True)
        old_cfg, new_cfg = dict(ck["config"]), cfg.to_dict()
        diff = {k for k in set(old_cfg) | set(new_cfg) if old_cfg.get(k) != new_cfg.get(k)} - RESUMABLE_CONFIG_CHANGES
        if diff:
            raise SystemExit(f"--init-from: model config differs in {sorted(diff)} (pick the matching --preset)")
        if ck.get("tokenizer_sha256") not in (None, tok_sha):
            raise SystemExit("--init-from: weights were trained with a different tokenizer")
        missing, unexpected = raw_model.load_state_dict(ck["model"], strict=False)
        if [m for m in missing if not m.startswith("head.")] or unexpected:
            raise SystemExit(f"--init-from failed: missing={list(missing)[:5]} unexpected={list(unexpected)[:5]}")
        log(f"Initialised from {args.init_from} ({ck.get('version')}, source step {ck.get('source_step')}): new run from step 0")
        del ck

    model = raw_model
    if ddp:
        model = torch.nn.parallel.DistributedDataParallel(raw_model, device_ids=[local_rank] if want_cuda else None)
    elif want_cuda and torch.cuda.device_count() > 1:
        log(f"Using {torch.cuda.device_count()} GPUs with DataParallel (prefer: torchrun --nproc_per_node N)")
        model = torch.nn.DataParallel(raw_model)
    if args.compile and hasattr(torch, "compile"):
        log("Compiling model with torch.compile...")
        model = torch.compile(model)

    val_batches = fixed_val_batches(val_src, cfg.context_length, args.batch, args.eval_batches) if master else None
    log(f"ZYRNEXA V5 {args.preset}: {sum(p.numel() for p in raw_model.parameters()):,} params | {max_steps:,} steps x "
        f"{effective_tokens_per_step} tok (batch {args.batch} x accum {args.grad_accum} x {world} proc)")

    def save_latest() -> None:
        if not master:
            return
        atomic_save({"version": "ZYRNEXA_V5", "model": raw_model.state_dict(), "optimizer": opt.state_dict(),
                     "scaler": scaler.state_dict() if use_scaler else None,
                     "step": step, "best_val": best_val, "bad_evals": bad_evals, "world": world, "val_sources": sorted(val_src),
                     "config": cfg.to_dict(), "args": vars(args),
                     "tokenizer_sha256": tok_sha, "sampler_rng": sampler.rng.bit_generator.state,
                     "torch_rng": torch.get_rng_state()}, latest)

    def barrier() -> None:
        if ddp:
            dist.barrier()
        elif xla and world > 1:
            xm.rendezvous("zx_barrier")

    def any_rank(flag: bool) -> bool:
        """True on every rank if the flag is set on rank 0 (keeps processes in lock-step)."""
        if ddp:
            t = torch.tensor([float(flag)], device=device)
            dist.broadcast(t, 0)
            return bool(t.item())
        if xla and world > 1:
            return bool(xm.mesh_reduce("zx_flag", float(flag), max))
        return flag

    boosts = [(kv.split("=")[0], float(kv.split("=")[1])) for kv in args.anneal_boost.split(",") if kv.strip()]

    def anneal_mult(name):
        for pre, m in boosts:
            if name.startswith(pre):
                return m
        return 1.0

    annealing = False
    t_session = time.perf_counter()
    session_steps = 0
    model.train()
    t_last, loss_acc, n_acc = time.perf_counter(), 0.0, 0
    causal_only_batches = masked_batches = 0
    stop_reason = "done"
    try:
        while step < max_steps:
            if args.ctx_switch_step and step >= args.ctx_switch_step and sampler.ctx != args.ctx2:
                sampler.ctx, sampler.batch = args.ctx2, max(1, args.batch * cfg.context_length // args.ctx2)
                log(f"CONTEXT switch at step {step}: windows of {sampler.ctx} tokens, micro-batch {sampler.batch}")
            if args.anneal_start_step and step >= args.anneal_start_step:
                if not annealing:
                    annealing = True
                    w = np.array([len(train_src[n]) * epochs[n] * anneal_mult(n) for n in sampler.names], dtype=np.float64)
                    sampler.probs = w / w.sum()
                    log(f"ANNEAL phase from step {step}: LR -> 0 linearly by {max_steps}; mix " +
                        ", ".join(f"{n} {p:.3f}" for n, p in zip(sampler.names, sampler.probs)))
                a0 = lr_at(args.anneal_start_step, max_steps, args.lr, args.warmup, args.min_lr_ratio)
                lr = a0 * max(0.0, (max_steps - step) / max(1, max_steps - args.anneal_start_step))
            else:
                lr = lr_at(step, max_steps, args.lr, args.warmup, args.min_lr_ratio)
            for g in opt.param_groups:
                g["lr"] = lr * g.get("lr_scale", 1.0)

            opt.zero_grad(set_to_none=True)
            accum_loss = 0.0

            for micro_step in range(args.grad_accum):
                x, y, d = sampler.next()
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                d = d.to(device, non_blocking=True) if d is not None else None
                if d is None:
                    causal_only_batches += 1
                else:
                    masked_batches += 1
                sync_ctx = model.no_sync() if ddp and micro_step < args.grad_accum - 1 else contextlib.nullcontext()
                with sync_ctx:
                    with torch.autocast(device_type=device.type, dtype=amp_dtype or torch.float16,
                                        enabled=amp_dtype is not None):
                        _, loss = model(x, y, doc_ids=d)
                        loss = loss.mean() / args.grad_accum

                    if not xla and not torch.isfinite(loss):
                        raise RuntimeError(f"Non-finite loss at step {step}")

                    if use_scaler:
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()

                if xla:
                    accum_loss = accum_loss + loss.detach()   # stays on device: no host sync per micro-step
                    xm.mark_step()                            # one small graph per micro-step (2 shapes: masked / causal)
                else:
                    accum_loss += loss.item()

            if xla:
                if world > 1:
                    xm.reduce_gradients(opt)                  # all-reduce (mean) across TPU cores
                gnorm_t = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
                opt.step()
                xm.mark_step()
                gnorm = gnorm_t
            elif use_scaler:
                scaler.unscale_(opt)
                gnorm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0).item()
                scaler.step(opt)
                scaler.update()
            else:
                gnorm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0).item()
                opt.step()

            if xla and session_steps < 3:   # per-core heartbeat: shows a core that stalls while others wait
                print(f"[core {rank}] step {step + 1} dispatched ({time.perf_counter() - t_session:.0f}s)", flush=True)
            session_steps += 1
            if xla and session_steps == 100:   # healthy: stop the 10-min stack dumps
                import faulthandler
                faulthandler.cancel_dump_traceback_later()
            step += 1
            loss_acc += accum_loss
            n_acc += 1

            if master and (step % 50 == 0 or step in (1, 2, 3, 5, 10, 20) or step == max_steps):
                if xla:   # loss_acc / gnorm stayed on the TPU; one host sync per 50 steps
                    loss_acc, gnorm = float(loss_acc), float(gnorm)
                dt = time.perf_counter() - t_last
                tps = n_acc * effective_tokens_per_step / dt
                eta_h = (max_steps - step) * effective_tokens_per_step / tps / 3600
                vram_gb = torch.cuda.max_memory_allocated() / 1e9 if want_cuda else 0.0
                if xla and step <= 200:   # early steps show compile vs hang
                    cd = met.metric_data("CompileTime")
                    log(f"  XLA compiles so far: {cd[0] if cd else 0} (should stop growing after the first steps)")
                mask_total = causal_only_batches + masked_batches
                causal_pct = 100.0 * causal_only_batches / max(mask_total, 1)
                rec = {"step": step, "train_loss": loss_acc / n_acc, "lr": lr, "grad_norm": gnorm,
                       "tok_per_s": round(tps), "eta_h": round(eta_h, 2), "vram_gb": round(vram_gb, 2),
                       "causal_only_pct": round(causal_pct, 1)}
                log_entry(log_path, rec)
                log(f"step {step:>6}/{max_steps} | loss {rec['train_loss']:.4f} | lr {lr:.2e} | "
                    f"gnorm {gnorm:.2f} | {tps:,.0f} tok/s | VRAM {vram_gb:.1f}GB | "
                    f"causal-only {causal_pct:.0f}% | ETA {eta_h:.1f} h")
                t_last, loss_acc, n_acc = time.perf_counter(), 0.0, 0
                causal_only_batches = masked_batches = 0

            if step % args.eval_every == 0 or step == max_steps:
                want_stop = False
                if master:
                    ev = evaluate(raw_model, val_batches, byte_len, device, amp_dtype)
                    improved = ev["mean_loss"] < best_val
                    if improved:
                        best_val, bad_evals = ev["mean_loss"], 0
                        atomic_save({"version": "ZYRNEXA_V5", "model": raw_model.state_dict(), "step": step,
                                     "val": ev, "config": cfg.to_dict(), "tokenizer_sha256": tok_sha}, best)
                    else:
                        bad_evals += 1
                    samples = {} if (args.no_samples or xla) else {p: sample_text(raw_model, tok, p) for p in SAMPLE_PROMPTS}
                    log_entry(log_path, {"step": step, "eval": ev, "samples": samples, "best": improved,
                                         "bad_evals": bad_evals})
                    log(f"  EVAL step {step}: mean val loss {ev['mean_loss']:.4f}"
                        f"{' (best)' if improved else f' (no gain {bad_evals}/{args.patience})'} | "
                        + " ".join(f"{n} {v['bpb']:.3f}bpb" for n, v in ev.items() if n != "mean_loss"))
                    for s in samples.values():
                        log(f"  SAMPLE {s[:160]!r}")
                    if args.patience > 0 and bad_evals >= args.patience:
                        want_stop = True
                stop_now = any_rank(want_stop)
                barrier()
                t_last = time.perf_counter()
                if stop_now:
                    log(f"Early stop: val loss has not improved for {args.patience} evals. best.pt = best model.")
                    stop_reason = "early_stop"
                    save_latest()
                    break

            if step % args.save_every == 0 or step == max_steps:
                save_latest()

            if args.stop_after_seconds and step % 50 == 0:
                if any_rank(time.perf_counter() - t_session > args.stop_after_seconds):
                    save_latest()
                    stop_reason = "stop_after_seconds"
                    log(f"Stopping at step {step}: session time budget {args.stop_after_seconds:.0f}s used; latest.pt saved.")
                    break

            if args.stop_after_step and step >= args.stop_after_step:
                save_latest()
                stop_reason = "stop_after_step"
                log(f"Stopping at step {step} as requested (--stop-after-step); latest.pt saved.")
                break

    except KeyboardInterrupt:
        log("\nInterrupted - saving latest checkpoint...")
        save_latest()
        log(f"Saved {latest} at step {step}. Re-run to resume.")
        return 130
    finally:
        if ddp and dist.is_initialized():
            dist.destroy_process_group()

    log(f"Training finished ({stop_reason}): {step} steps, best mean val loss {best_val:.4f}. Checkpoints in {out}")
    return 0


def _xla_worker(index: int) -> None:
    import faulthandler
    faulthandler.dump_traceback_later(600, repeat=True)   # every 10 min: where each core is (finds hangs fast)
    try:
        rc = main()
    except BaseException:
        # torch_xla.launch collects worker results in core order, so a crash on core 4 stays invisible while
        # the launcher waits on core 0, and the other cores wait forever in the gradient all-reduce
        # (a "hang"). Print the error here and kill the whole run at once.
        import traceback
        print(f"[core {index}] CRASHED:\n{traceback.format_exc()}", flush=True)
        sys.stderr.flush()
        os._exit(1)
    if rc:
        raise SystemExit(rc)


if __name__ == "__main__":
    if "--device" in sys.argv and sys.argv[sys.argv.index("--device") + 1] == "xla":
        import torch_xla
        torch_xla.launch(_xla_worker)   # one process per TPU core
        sys.exit(0)
    sys.exit(main())
