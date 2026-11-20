"""CPU vLLM tests with persistent partial results. Only completed batches are scored."""
import sys,json,time
from pathlib import Path
import numpy as np
from serving_prompts import inputs
def main():
    import os
    if os.getenv('TWIN_LOCAL_CPU_GROUP')=='1':
        from local_cpu_group import use_local_cpu_group
        use_local_cpu_group()
    import torch
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    from vllm import LLM,SamplingParams
    if os.getenv("TWIN_CPU_TORCH_LINEAR")=="1":
        from vllm import _cpu_ops as cpu_ops
        assert not torch.cpu._is_amx_tile_supported()
        cpu_ops._supports_onednn=False
        print("vLLM CPU dense dispatch uses its built-in torch linear fallback",flush=True)
    model,which,out=sys.argv[1:4];model=str(Path(model).resolve());on=which=='on'
    cfg=dict(model=model,tokenizer=model,tensor_parallel_size=1,dtype='bfloat16',enforce_eager=True,max_model_len=224,max_num_seqs=4,max_num_batched_tokens=224,
             kv_cache_memory_bytes=96*1024**2,enable_prefix_caching=on,disable_log_stats=False)
    if 'quantization_config' in json.loads((Path(model)/'config.json').read_text()):cfg['quantization']='awq'
    print('initializing',which,model,flush=True)
    disk=os.getenv('TWIN_FILE_CPU_WEIGHTS')
    if disk:
        from cpu_file_tensors import MappedCpuWeights,self_check,persist_processed_quantized_layers
        self_check(disk)
        post=persist_processed_quantized_layers(disk) if os.getenv("TWIN_PROCESSED_CPU_WEIGHTS")=="1" else {}
        with MappedCpuWeights(disk) as mapping:
            llm=LLM(**cfg)
        print('file backed allocation count and bytes',mapping.count,mapping.bytes,post,flush=True)
    else:
        llm=LLM(**cfg)
    print('engine initialized',flush=True)
    sam=SamplingParams(temperature=0,max_tokens=2,ignore_eos=True);llm.generate(['EV charging audit.'],sam,use_tqdm=False)
    out=Path(out);rows=json.loads(out.read_text()) if out.exists() else []
    for shared in [True,False]:
        prompts=inputs(shared)
        for conc in [1,4]:
            for repeat in range(2):
                if any(r['shared']==shared and r['concurrency']==conc and r['repeat']==repeat for r in rows):continue
                if hasattr(llm,'reset_prefix_cache'):llm.reset_prefix_cache()
                duration=[];resp=[];toks=[];prompt_toks=[];tt=[];cached=[];start=time.perf_counter()
                for j in range(0,len(prompts),conc):
                    st=time.perf_counter();batch=llm.generate(prompts[j:j+conc],sam,use_tqdm=False)
                    duration.extend([time.perf_counter()-st]*len(batch))
                    for v in batch:
                        o=v.outputs[0];resp.append(o.text);toks.append(len(o.token_ids));prompt_toks.append(len(v.prompt_token_ids));cached.append(getattr(v,'num_cached_tokens',0) or 0)
                        m=getattr(v,'metrics',None)
                        if m and getattr(m,'first_token_latency',None) is not None:tt.append(float(m.first_token_latency))
                elapsed=time.perf_counter()-start
                rows.append(dict(shared=shared,cache=on,concurrency=conc,repeat=repeat,requests=len(prompts),elapsed=elapsed,requests_s=len(prompts)/elapsed,output_tokens_s=sum(toks)/elapsed,
                                 p50_batch_wall_s=float(np.median(duration)),p95_batch_wall_s=float(np.quantile(duration,.95)),first_token_s=float(np.median(tt)) if tt else None,
                                 input_tokens=sum(prompt_toks),output_tokens=sum(toks),cached_tokens=sum(cached),responses=resp))
                out.write_text(json.dumps(rows,indent=2));print(which,shared,conc,repeat,elapsed,flush=True)
if __name__=='__main__':main()
