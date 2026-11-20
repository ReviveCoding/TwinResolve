"""Recreate final tied-output native logits from exported last hidden vectors in the recorded Q6_K head."""
import argparse,struct,subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from setup_kernel import ROOT

def gguf_output(path):
    basics={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    with open(path,'rb') as f:
        def unpack(fmt):return struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))[0]
        def string():return f.read(unpack('Q')).decode()
        def skip(kind,n=1):
            if kind in basics:f.seek(basics[kind]*n,1)
            elif kind==8:
                for _ in range(n):length=unpack('Q');f.seek(length,1)
            elif kind==9:
                for _ in range(n):
                    element=unpack('I');count=unpack('Q');skip(element,count)
            else:raise ValueError(kind)
        assert f.read(4)==b'GGUF' and unpack('I')==3
        nt=unpack('Q');ng=unpack('Q');alignment=32
        for _ in range(ng):
            key=string();kind=unpack('I')
            if key=='general.alignment':alignment=unpack('I')
            else:skip(kind)
        result=None
        for _ in range(nt):
            key=string();nd=unpack('I');shape=[unpack('Q') for _ in range(nd)];kind=unpack('I');offset=unpack('Q')
            if key=='token_embd.weight':result=(shape,kind,offset)
        base=(f.tell()+alignment-1)//alignment*alignment
    shape,kind,offset=result;assert shape==[2560,151936] and kind==14,(shape,kind)
    return base+offset

def export(run,nrows=151936,limit=None):
    path=ROOT/'cache/qwen.gguf';m=pd.read_csv(run/'qwen_forward.csv');m=m.iloc[:limit] if limit else m;n=len(m);d=2560
    prog=ROOT/'cache/native_logits'
    dest=run/f'head_logits_{nrows}.f32'
    with open(dest,'wb') as wr:
        subprocess.run([str(prog),str(run/'qwen_hidden.bin'),str(d),str(gguf_output(path)),'2100',str(n),str(nrows),str(path)],stdout=wr,check=True)
    z=np.memmap(dest,dtype=np.float32,shape=(n,nrows),mode='r')
    err=np.max(np.abs(z[:,32:34]-m[['logit_A','logit_B']].to_numpy()))
    print('head reconstruction',n,nrows,float(err),flush=True)
    if err>.002:raise RuntimeError(f'Head implementation mismatch, max letter logit error {err}')
    return z
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dir',type=Path);p.add_argument('--rows',type=int,default=151936);a=p.parse_args();export(a.dir,a.rows)
