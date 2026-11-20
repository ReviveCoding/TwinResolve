"""Use PyTorch's actual ProcessLocalGroup for a CPU-only, single-rank execution with no interprocess network."""
import inspect,os
def use_local_cpu_group():
    import torch
    import torch.distributed as dist
    import torch.testing._internal.distributed.multi_threaded_pg
    if int(os.environ.get('WORLD_SIZE','1'))!=1:raise ValueError('Process local transport is intended only for one worker here')
    def use_local(fn):
        sig=inspect.signature(fn)
        def wrapped(*args,**kwargs):
            bound=sig.bind_partial(*args,**kwargs)
            backend=bound.arguments.get('backend')
            if backend in ('gloo','cpu:gloo','cpu:gloo,cuda:gloo'):
                if bound.arguments.get('world_size',1) not in (1,-1):raise ValueError('single rank only')
                ranks=bound.arguments.get('ranks')
                if ranks is not None and list(ranks)!=[0]:raise ValueError('single rank only')
                bound.arguments['backend']='threaded'
            return fn(*bound.args,**bound.kwargs)
        return wrapped
    dist.init_process_group=use_local(dist.init_process_group);dist.new_group=use_local(dist.new_group)
def validate():
    import torch,torch.distributed as dist
    from datetime import timedelta
    use_local_cpu_group();dist.init_process_group(backend='gloo',store=dist.HashStore(),rank=0,world_size=1,timeout=timedelta(seconds=15))
    x=torch.tensor([1.,2.,5.]);out=[torch.zeros_like(x)];dist.all_gather(out,x)
    assert torch.equal(out[0],x);dist.all_reduce(x);assert x.sum()==8
    dist.barrier();dist.destroy_process_group();print('All-gather, reduction and barrier verified with one local worker.',flush=True)
if __name__=='__main__':validate()
