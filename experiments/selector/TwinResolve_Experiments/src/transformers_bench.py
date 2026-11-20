"""Greedy Transformers CPU comparison under exactly the vLLM requests and output allowance."""
import os,sys,json,time
from pathlib import Path
import numpy as np
from serving_prompts import inputs
def main():
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM,LogitsProcessor,LogitsProcessorList
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    path,out=map(Path,sys.argv[1:3]);tok=AutoTokenizer.from_pretrained(path,local_files_only=True,padding_side='left')
    model=AutoModelForCausalLM.from_pretrained(path,dtype=torch.bfloat16,local_files_only=True,attn_implementation='sdpa').eval()
    if os.getenv('TWIN_AWQ_REFERENCE_MATMUL')=='1':
        from gptqmodel.nn_modules.qlinear.torch_aten_kernel_awq import TorchAtenAwqLinear
        quant=[m for m in model.modules() if isinstance(m,TorchAtenAwqLinear)]
        assert len(quant)>0
        for m in quant:m.linear_mode='train'
        print('Native GPT-QModel call-local AWQ dequantization path, no gradients',len(quant),flush=True)
    if os.getenv('TWIN_HF_DISK_OFFLOAD'):
        from accelerate import disk_offload
        model=disk_offload(model,offload_dir=os.environ['TWIN_HF_DISK_OFFLOAD'],execution_device=torch.device('cpu'),offload_buffers=True)
        print('Transformers accelerate CPU disk offload initialized',flush=True)
    class First(LogitsProcessor):
        def __init__(self):self.t=None
        def __call__(self,ids,scores):
            if self.t is None:self.t=time.perf_counter()
            return scores
    def batch(text):
        inp=tok(text,return_tensors='pt',padding=True,add_special_tokens=True);clk=First();st=time.perf_counter()
        with torch.inference_mode():
            r=model.generate(**inp,max_new_tokens=2,min_new_tokens=2,do_sample=False,use_cache=True,pad_token_id=tok.pad_token_id,logits_processor=LogitsProcessorList([clk]))
        dur=time.perf_counter()-st;new=r[:,inp.input_ids.shape[1]:]
        return dur,clk.t-st,tok.batch_decode(new,skip_special_tokens=False),int(inp.attention_mask.sum()),new.numel()
    print('loaded weights',flush=True);batch(['EV charging audit.']);print('warm-up finished',flush=True);rows=json.loads(out.read_text()) if out.exists() else []
    for shared in [True,False]:
        prompts=inputs(shared)
        for c in [1,4]:
            for repeat in range(2):
                if any(r['shared']==shared and r['concurrency']==c and r['repeat']==repeat for r in rows):continue
                durations=[];tt=[];responses=[];nt=0;ni=0;st=time.perf_counter()
                for j in range(0,len(prompts),c):
                    dur,first,txt,numi,numo=batch(prompts[j:j+c]);durations.extend([dur]*len(txt));tt.extend([first]*len(txt));responses+=txt;nt+=numo;ni+=numi
                elapsed=time.perf_counter()-st
                rows.append(dict(shared=shared,cache=False,concurrency=c,repeat=repeat,requests=len(prompts),elapsed=elapsed,requests_s=len(prompts)/elapsed,output_tokens_s=nt/elapsed,
                    p50_batch_wall_s=float(np.median(durations)),p95_batch_wall_s=float(np.quantile(durations,.95)),first_token_s=float(np.median(tt)),input_tokens=ni,output_tokens=nt,responses=responses))
                out.write_text(json.dumps(rows,indent=2));print(shared,c,repeat,elapsed,flush=True)
if __name__=='__main__':main()
