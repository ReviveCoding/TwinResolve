"""Prepare sorted, checkpointable prompts and combine native features with true GGUF head logits."""
import argparse,ast,hashlib,sys
from pathlib import Path
import numpy as np
import pandas as pd
p=argparse.ArgumentParser()
p.add_argument('phase',choices=['prepare','collect']);p.add_argument('work',type=Path);p.add_argument('out',type=Path);p.add_argument('model',type=Path);p.add_argument('--gguf',type=Path)
a=p.parse_args();w=a.work;out=a.out
src=Path(__file__).with_name('operator_tasks.py')
parts=[n for n in ast.parse(src.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in ('make_row','prompt')]
scope={'np':np};exec(compile(ast.Module(parts,type_ignores=[]),str(src),'exec'),scope)
rows=[scope['make_row'](s,g,j) for s,n in [(0,36),(1,64)] for g in range(n) for j in range(4)]
prompts=[scope['prompt'](r) for r in rows];key=lambda s:hashlib.sha256(s.encode()).hexdigest();unique=list(dict.fromkeys(prompts))
cache=w/'operator_cache';native=w/'native_raw';native.mkdir(exist_ok=True)
if a.phase=='prepare':
    cached=[s for s in unique if (cache/(key(s)+'.npz')).exists()]
    remaining=[s for s in unique if s not in cached]
    matches=cached[::max(1,len(cached)//8)][:8]
    todo=unique
    (w/'prompts.tsv').write_text(''.join(key(s)+'\t'+s+'\n' for s in todo))
    print(len(unique),len(remaining),len(matches))
else:
    check=[];feats={};length={}
    for s in unique:
        k=key(s);old=cache/(k+'.npz');new=native/(k+'.bin')
        if new.exists():
            buf=new.read_bytes();n=int(np.frombuffer(buf[:4],dtype=np.int32)[0]);h=np.frombuffer(buf[4:],dtype=np.float32)
            if old.exists():
                z=np.load(old);v=z['h'];assert n==int(z['n'])
                cosine=float(np.dot(h,v)/(np.linalg.norm(h)*np.linalg.norm(v)));check.append(cosine)
                assert cosine>.999,(k,cosine)
        else:
            z=np.load(old);n=int(z['n']);h=z['h']
        feats[s]=h;length[s]=n
    if a.gguf:sys.path.insert(0,str(a.gguf))
    from gguf import GGUFReader,dequantize
    m=GGUFReader(str(a.model));ids=list(map(int,(native/'ids.txt').read_text().split()))
    tensor=next((t for t in m.tensors if t.name=='output.weight'),None)
    if tensor is None:tensor=next(t for t in m.tensors if t.name=='token_embd.weight')
    hd=np.asarray(dequantize(np.asarray(tensor.data[ids]),tensor.tensor_type),np.float32)
    x=np.stack([feats[s] for s in prompts]);assert x.shape[1]==hd.shape[1]
    np.savez_compressed(w/'operator_features.npz',x=x,lg=x@hd.T,length=np.array([length[s] for s in prompts]))
    pd.DataFrame(rows).to_csv(out/'operator_tasks.csv.gz',index=False)
    import json
    (out/'operator_parity.json').write_text(json.dumps(dict(unique=len(unique),reused_http=len(unique)-len(list(native.glob('*.bin'))),overlap=len(check),min_cosine=min(check) if check else None,token_ids=ids,head=tensor.name)))
