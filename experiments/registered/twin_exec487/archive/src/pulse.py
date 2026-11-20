from pathlib import Path
import json,itertools
import numpy as np
from scipy.special import softmax
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'replayed'
D.mkdir(exist_ok=True)
def trace(r,scheme,rep):
 lo=[8.]*3
 if scheme=='long':return np.r_[lo,[16.]*(2*r),lo,lo]
 a,b=(r-1,r+1) if scheme=='contrast' and rep else (r,r)
 return np.r_[lo,[16.]*a,lo,[16.]*b,lo]
def response(input_,lag,cap,soft=False):
    arr=np.r_[np.full(3,8.),input_];out=[]
    for k in range(3,len(arr)):
        v=arr[k];m=min(arr[k-lag:k+1])
        if soft and lag>0:m=min(v,.55*m+.45*(.45*arr[k-1]+.30*arr[k-2]+.25*arr[k-3]))
        out.append(min(m,cap))
    return np.array(out)
def theorem():
    errors=[]
    for r,d,c in itertools.product([2,3],range(4),range(4,33)):
        a=trace(r,'contrast',0);b=trace(r,'contrast',1)
        assert len(a)==len(b) and a.sum()==b.sum() and sum(np.diff(a)!=0)==sum(np.diff(b)!=0)
        diff=response(b,d,c).sum()-response(a,d,c).sum()
        truth=(min(c,16)-min(c,8))*int(r==d)
        errors.append(abs(diff-truth))
    return {'n':len(errors),'max_error':float(max(errors))}
def simulate():
    N=4096;sig=.75;world=list(itertools.product(range(4),range(4,25,2)))
    lg,cp=np.array(world).T;res={}
    for mode in [False,True]:
        rg=np.random.default_rng([910831,143,int(mode)])
        ids=rg.integers(len(world),size=N);lost=rg.uniform(0,6,size=N)*3
        cand=np.full(3,16.)
        true3=np.array([response(cand,l,c,mode).sum()-3*min(8,c) for l,c in world])
        # Same known 3-slot transfer and donor loss for every probe design.
        truth=true3[ids]-lost
        hard3=np.array([response(cand,l,c,False).sum()-3*min(c,8) for l,c in world])
        k=[(r,rep) for r in (2,3) for rep in (0,1)];length=[len(trace(r,'long',rep)) for r,rep in k]
        noise=rg.normal(0,sig,(N,sum(length)))
        for scheme in ('long','repeat','contrast'):
            templates=[];actual=[]
            for l,c in world:
                ts=[trace(r,scheme,rep) for r,rep in k]
                templates.append(np.concatenate([response(u,l,c,False) for u in ts]))
                actual.append(np.concatenate([response(u,l,c,mode) for u in ts]))
            template=np.stack(templates);measured=np.stack(actual)[ids]+noise
            stops=np.r_[0,np.cumsum(length)[:-1]]
            for channel in ('total','wave'):
                if channel=='total':
                    tr=np.add.reduceat(template,stops,axis=1)/np.sqrt(length)
                    obs=np.add.reduceat(measured,stops,axis=1)/np.sqrt(length)
                else:tr=template;obs=measured
                K=(tr*tr).sum(1)[None,:]-2*obs@tr.T
                probs=softmax(-K/(2*sig**2),axis=1)
                dprobs=np.column_stack([probs[:,lg==i].sum(1) for i in range(4)])
                ok=cp[ids]>8
                correct=(dprobs.argmax(1)==lg[ids])[ok]
                take=(probs@hard3)>lost
                regret=np.maximum(truth,0)-np.where(take,truth,0)
                res[('soft' if mode else 'hard')+'_'+scheme+'_'+channel]={'lag_acc':float(correct.mean()),'regret':float(regret.mean()),'sign_error':float((take!=(truth>0)).mean())}
    return res
if __name__=='__main__':
 out={'algebra':theorem(),'bench':simulate()};(D/'pulse.json').write_text(json.dumps(out,indent=2))
 print(out)
