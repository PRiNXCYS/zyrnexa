import torch, torch_xla, torch_xla.core.xla_model as xm, torch_xla.runtime as xr
def fn(i):
    d = torch_xla.device()
    t = torch.ones(4, device=d) * (xr.global_ordinal() + 1)
    xm.all_reduce(xm.REDUCE_SUM, [t]); xm.mark_step()
    print('rank', xr.global_ordinal(), 'of', xr.world_size(), '->', t.cpu().tolist(), flush=True)
if __name__ == '__main__':
    torch_xla.launch(fn, args=())
