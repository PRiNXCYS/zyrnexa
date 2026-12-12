import numpy as np, torch, torch_xla, torch_xla.core.xla_model as xm, torch_xla.runtime as xr, torch_xla.distributed.spmd as xs
import torch_xla.debug.metrics as met
xr.use_spmd(); n = xr.global_runtime_device_count()
mesh = xs.Mesh(np.arange(n), (n, 1), ("fsdp", "model")); dev = torch_xla.device()
c = lambda: int(met.metric_data("CompileTime")[0]) if met.metric_data("CompileTime") else 0
spec = lambda t: torch_xla._XLAC._get_xla_sharding_spec(t)
cases = {}
cases["data_unannotated"] = torch.randn(32).to(dev)
p = torch.nn.Parameter(torch.randn(32).to(dev)); cases["param_unannotated"] = p
w = torch.randn(64, 32).to(dev); xs.mark_sharding(w, mesh, ("fsdp", None))
cases["output_1d_from_graph"] = (p * 2)
cases["output_2d_sharded"] = (w * 2)
xm.mark_step(); xm.wait_device_ops()
for k, t in cases.items():
    c0 = c(); r1 = None
    try:
        sh = torch_xla._XLAC._get_local_shards([t]); r1 = "shards ok"
    except Exception as e:
        r1 = "shards FAIL"
    c1 = c(); t.cpu(); c2 = c(); t.cpu(); c3 = c()
    print(f"{k:24s} spec={spec(t)!r:40s} {r1} | compiles: shards {c1-c0}, cpu#1 {c2-c1}, cpu#2 {c3-c2}")
