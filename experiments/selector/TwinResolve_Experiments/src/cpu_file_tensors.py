"""File-backed large CPU tensor allocations for an explicitly labeled constrained-memory inference run."""
from math import prod
import os
import tempfile
import torch
from torch.utils._python_dispatch import TorchDispatchMode


class MappedCpuWeights(TorchDispatchMode):
    def __init__(self,directory,minimum=512*1024):
        super().__init__(); self.directory=directory; self.minimum=minimum; self.count=0; self.bytes=0

    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        kw=kwargs or {}
        if func in (torch.ops.aten.empty.memory_format,torch.ops.aten.zeros.default) and args and isinstance(args[0],(list,tuple)):
            device=kw.get('device') or torch.device('cpu');shape=args[0];dtype=kw.get('dtype') or torch.get_default_dtype()
            if torch.device(device).type=='cpu' and kw.get('layout') in (None,torch.strided) and not kw.get('pin_memory') and kw.get('memory_format') in (None,torch.contiguous_format,torch.preserve_format):
                n=prod(shape);size=n*dtype.itemsize
                if size>=self.minimum:
                    fd,path=tempfile.mkstemp(prefix='param-',dir=self.directory)
                    try:
                        os.ftruncate(fd,size);v=torch.from_file(path,shared=True,size=n,dtype=dtype).reshape(shape)
                    finally:
                        os.close(fd);os.unlink(path)
                    self.count+=1;self.bytes+=size
                    return v
        return func(*args,**kw)


def self_check(directory):
    with MappedCpuWeights(directory,1) as m:
        x=torch.empty((2,3),dtype=torch.float32);x.copy_(torch.tensor([[1.,2.,3.],[4.,5.,6.]]));y=torch.zeros((3,1));y.add_(1)
    assert (x@y).flatten().tolist()==[6.,15.] and m.count>=2


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as directory:self_check(directory)


def persist_processed_quantized_layers(directory):
    """Keep vLLM's native AWQ layout, weights and arithmetic; make large post-load kernel outputs evictable."""
    import ctypes
    import gc
    from vllm.model_executor.layers.quantization.auto_awq import AutoAWQMarlinLinearMethod
    method=AutoAWQMarlinLinearMethod.process_weights_after_loading
    state={'layers':0,'bytes':0}
    def backed(self,layer):
        method(self,layer)
        for param in layer.parameters(recurse=False):
            t=param.data
            if t.device.type!='cpu' or t.numel()*t.element_size()<256*1024:continue
            with MappedCpuWeights(directory,1):
                copy=torch.empty(tuple(t.shape),dtype=t.dtype,device='cpu')
            copy.copy_(t);param.data=copy;state['bytes']+=t.numel()*t.element_size()
            del t
        state['layers']+=1
        if state['layers']%24==0:
            gc.collect();ctypes.CDLL(None).malloc_trim(0);print('AWQ layers transferred to file-backed storage',state['layers'],flush=True)
    AutoAWQMarlinLinearMethod.process_weights_after_loading=backed
    return state
