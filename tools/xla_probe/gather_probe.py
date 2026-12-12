import numpy as np, torch, torch_xla, torch_xla.core.xla_model as xm, torch_xla.runtime as xr, torch_xla.distributed.spmd as xs
import torch_xla.debug.metrics as met
xr.use_spmd(); n = xr.global_runtime_device_count()
mesh = xs.Mesh(np.arange(n), (n, 1), ("fsdp", "model"))
dev = torch_xla.device()
c = lambda: int(met.metric_data("CompileTime")[0]) if met.metric_data("CompileTime") else 0
ref = torch.randn(64, 32)
w = ref.to(dev); xs.mark_sharding(w, mesh, ("fsdp", None)); w2 = w * 2; xm.mark_step()
print("start", c())
a = w2.cpu(); print("cpu() #1", c()); b = w2.cpu(); print("cpu() #2 same tensor", c())
w3 = w * 3; xm.mark_step(); print("new step", c()); w3.cpu(); print("cpu() on new tensor same shape", c())
xm.wait_device_ops(); sh = torch_xla._XLAC._get_local_shards([w3])
print("local shards type", type(sh), type(sh[0]), len(sh[0]), type(sh[0][0]))
print("tuple", [(type(x), getattr(x, 'shape', x)) for x in sh[0][0]])
def gather(ts):
    out = []
    for t, shards in zip(ts, torch_xla._XLAC._get_local_shards(ts)):
        spec = torch_xla._XLAC._get_xla_sharding_spec(t)
        if not spec or "replicated" in spec:
            out.append(shards[0][0].clone()); continue
        assert spec.startswith("{devices=[%d,1" % n) or spec.startswith("{devices=[%d]" % n), spec
        parts = sorted(shards, key=lambda s: int(str(s[1]).split(":")[-1]))
        out.append(torch.cat([p[0] for p in parts], 0))
    return out
xm.wait_device_ops(); c0 = c()
w4 = w * 4; r = torch.randn(32).to(dev); r2 = r + 1; xm.mark_step(); xm.wait_device_ops(); c1 = c()
g = gather([w4, r2])
print("gather exact:", torch.equal(g[0], ref * 4), torch.allclose(g[1], r.cpu() + 1), "| compiles during gather:", c() - c1, "| devices", [str(s[1]) for s in torch_xla._XLAC._get_local_shards([w4])[0]])
