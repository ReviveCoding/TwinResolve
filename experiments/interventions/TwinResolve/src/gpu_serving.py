"""Optional GPU-only original-engine comparison. Results are recorded only by a successful real run."""
import argparse,csv,hashlib,json,random,subprocess,sys,time
from pathlib import Path
import numpy as np
from setup_kernel import ROOT

def cases(common,rep):
    ids=['Mercury','Venus','Earth','Mars']
    # A common non-outcome instruction is long enough to cross the vLLM prefix-cache block boundary.
    return ['<|im_start|>user\n'+('Shared' if common else ids[i])+f' protocol {rep}. '+
      'Use only the minutes until departure shown by each charging session. Return the vehicle leaving sooner. '
      'The two values use the same unit, both vehicles are plugged in, and no other state should affect the answer. '
      +'A '+str([2,8,4,9][i])+', B '+str([9,3,6,5][i])+'. Answer A or B only. /no_think<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n' for i in range(4)]

def worker(a):
    import torch
    if not torch.cuda.is_available():raise RuntimeError('A visible CUDA GPU is required for this comparison.')
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True);tok.padding_side='left'
    if tok.pad_token_id is None:tok.pad_token_id=tok.eos_token_id
    if a.engine=='hf':
        from transformers import AutoModelForCausalLM
        model=AutoModelForCausalLM.from_pretrained(a.model,torch_dtype=torch.bfloat16,device_map={'':'cuda:0'},local_files_only=True).eval()
        def generate(prompts):
            inp=tok(prompts,add_special_tokens=False,return_tensors='pt',padding=True).to('cuda')
            with torch.inference_mode():z=model.generate(**inp,do_sample=False,max_new_tokens=1,pad_token_id=tok.pad_token_id)
            torch.cuda.synchronize()
            return z[:,-1].cpu().tolist()
    else:
        from vllm import LLM,SamplingParams
        model=LLM(model=a.model,dtype='bfloat16',tensor_parallel_size=1,max_model_len=512,max_num_seqs=4,enable_prefix_caching=bool(a.cache),gpu_memory_utilization=a.gpu_memory,enforce_eager=True)
        samp=SamplingParams(temperature=0,max_tokens=1)
        def generate(prompts):
            return [int(k.outputs[0].token_ids[0]) for k in model.generate(prompts,samp,use_tqdm=False)]
    # Use synthetic, disjoint rep namespaces. Warm-up never contains any later full test prompt.
    rows=[]
    for rep in range(a.reps):
        prompt=cases(a.shared,rep);warm=prompt[0].split('A '+str(2)+', B ')[0]+'\nWarmup complete.' if a.shared else 'TwinResolve warm start.'
        start=time.perf_counter();generate([warm]);warmup=time.perf_counter()-start
        for i in range(0,4,a.concurrency):
            t=time.perf_counter();answer=generate(prompt[i:i+a.concurrency]);elapsed=time.perf_counter()-t
            for j,tid in enumerate(answer):
                s=tok.decode([tid]).strip();ix=i+j;rows.append([a.engine,a.cache,a.shared,a.concurrency,rep,ix,tid,s,int(s==('A' if ix%2==0 else 'B')),elapsed,warmup,torch.cuda.get_device_name(0),a.model])
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True,help='Same local BF16 Qwen3-4B snapshot in both engines');p.add_argument('--out',type=Path,required=True);p.add_argument('--worker',action='store_true');p.add_argument('--engine',choices=['hf','vllm']);p.add_argument('--cache',type=int,default=0);p.add_argument('--shared',type=int,default=1);p.add_argument('--concurrency',type=int,default=1);p.add_argument('--reps',type=int,default=5);p.add_argument('--gpu-memory',type=float,default=.78);a=p.parse_args()
    if a.worker:
        rows=worker(a)
        with a.out.open('w',newline='') as f:
            w=csv.writer(f);w.writerow('engine cache shared concurrency rep request generated_token text exact one_token_batch_seconds setup_seconds gpu model'.split());w.writerows(rows)
        return
    a.out.mkdir(parents=True,exist_ok=True);matrix=[(e,c,s,k) for e,c in [('hf',0),('vllm',0),('vllm',1)] for s in [0,1] for k in [1,4]];random.Random(6291).shuffle(matrix)
    for e,c,s,k in matrix:
        target=a.out/f'{e}_cache{c}_shared{s}_c{k}.csv'
        subprocess.run([sys.executable,__file__,'--worker','--model',a.model,'--out',str(target),'--engine',e,'--cache',str(c),'--shared',str(s),'--concurrency',str(k),'--reps',str(a.reps),'--gpu-memory',str(a.gpu_memory)],check=True)
    (a.out/'run_config.json').write_text(json.dumps(dict(engine_cells=len(matrix),order=matrix,reps=a.reps,dtype='bfloat16',generation='one greedy token',revision='supply same local snapshot to both engines'),indent=2))
if __name__=='__main__':main()
