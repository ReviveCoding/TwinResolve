"""Summarize completed engine cells with matched-workload and cache output checks."""
from pathlib import Path
import json
import sys

import pandas as pd

p = Path(sys.argv[1]); items=[]
for model, engines in {
    'Qwen3-0.6B BF16': [('Transformers','off','transformers_q06.json'),('vLLM','on','vllm_q06s_on.json'),('vLLM','off','vllm_q06s_off.json')],
    'Qwen3-4B AWQ': [('Transformers','off','transformers_awq.json'),('vLLM','on','vllm_awqs_on.json'),('vLLM','off','vllm_awqs_off.json')],
    'Qwen3-4B GGUF Q4_K_M': [('llama.cpp','on','llama_gguf_on.json'),('llama.cpp','off','llama_gguf_off.json')],
}.items():
    for engine,cache,filename in engines:
        src=p/filename
        if not src.exists():continue
        rows=json.loads(src.read_text())
        for cell in rows:
            assert cell['requests']==4 and cell['output_tokens']==8
            items.append(dict(model=model,engine=engine,cache=cache,**{k:v for k,v in cell.items() if k!='cache'}))
if items:
    frame=pd.DataFrame(items);summary=[];parity=[]
    for (model,engine,cache,shared,conc),d in frame.groupby(['model','engine','cache','shared','concurrency']):
        summary.append((model,engine,cache,shared,conc,len(d),d.requests.sum(),d.elapsed.sum(),d.requests.sum()/d.elapsed.sum(),d.output_tokens.sum()/d.elapsed.sum(),d.p50_batch_wall_s.mean(),d.p95_batch_wall_s.mean(), 'client request' if engine=='llama.cpp' else 'generate batch',d.first_token_s.mean() if d.first_token_s.notna().any() else None,d.cached_tokens.sum() if 'cached_tokens' in d and d.cached_tokens.notna().any() else None))
    for (model,shared,conc,repeat),d in frame.groupby(['model','shared','concurrency','repeat']):
        def compare(base,method,label):
            assert len(base)<=1 and len(method)<=1
            if len(base)!=1 or len(method)!=1:return
            a,b=base.iloc[0],method.iloc[0]
            assert a.requests==b.requests==len(a.responses)==len(b.responses)
            same=sum(x==y for x,y in zip(a.responses,b.responses))
            parity.append((model,shared,conc,repeat,label,a.requests,same,a.input_tokens,b.input_tokens))
        for enabled in ['on','off']:
            compare(d[d.engine=='Transformers'],d[(d.engine=='vLLM')&(d.cache==enabled)],f'vLLM {enabled} vs Transformers')
        for engine in ('vLLM','llama.cpp'):
            compare(d[(d.engine==engine)&(d.cache=='off')],d[(d.engine==engine)&(d.cache=='on')],f'{engine} cache on vs off')
    pd.DataFrame(summary,columns='model engine cache shared concurrency repeats requests wall_seconds requests_s output_tokens_s mean_p50_seconds mean_p95_seconds latency_scope median_first_token_mean cached_input_tokens'.split()).to_csv(p/'engine_summary.csv',index=False)
    pd.DataFrame(parity,columns='model shared concurrency repeat comparison requests same_output base_input_tokens candidate_input_tokens'.split()).to_csv(p/'engine_parity.csv',index=False)
