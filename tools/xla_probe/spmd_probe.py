import os, time, numpy as np, torch
import torch_xla, torch_xla.core.xla_model as xm, torch_xla.runtime as xr, torch_xla.distributed.spmd as xs
import torch_xla.debug.metrics as met
xr.use_spmd()
n = xr.global_runtime_device_count()
print("devices", n, xm.xla_device())
mesh = xs.Mesh(np.arange(n), (n, 1), ("fsdp", "model"))
dev = torch_xla.device()
w = torch.randn(64, 32).to(dev); xs.mark_sharding(w, mesh, ("fsdp", None))
x = torch.randn(16, 32).to(dev); xs.mark_sharding(x, mesh, ("fsdp", None))
z = torch.zeros_like(w); xs.mark_sharding(z, mesh, ("fsdp", None))
y = x @ w.t(); xm.mark_step()
print("spec w", torch_xla._XLAC._get_xla_sharding_spec(w), "| z", torch_xla._XLAC._get_xla_sharding_spec(z), "| y", torch_xla._XLAC._get_xla_sharding_spec(y))
c = w.cpu(); print("cpu gather shape", c.shape)
print("shard shapes", [s.data.shape for s in w.addressable_shards][:2] if hasattr(w,'addressable_shards') else "n/a")
print("compiles", met.metric_data("CompileTime")[0])
