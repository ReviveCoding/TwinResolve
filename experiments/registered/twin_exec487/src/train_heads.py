from pathlib import Path
import numpy as np,json,sys,os,multiprocessing as mp
from sklearn.linear_model import Ridge
import native as nt
from cohort import offer_starts
from frozen import choose
D=nt.D;O=nt.O
def init_worker(reg):
 nt.lib();nt.tables(reg)
def collect(i):
    feats=[];targets=[];ident=[]
    for j in range(8):
        for k in range(2):
            day=days[i,j,k];par=pars['mix'][i,j];args=(day,par,starts[i,j,k],6,0,0,72,1,1.,(i*8+j)*2+k)
            y,_=nt.run(*args,99,1,0.,0,-1);f=np.zeros((4,79));n=nt.features(f)
            for c in range(n):
                a,_=nt.run(*args,99,1,0.,0,c);delta=y[6:14]-a[6:14];ben=np.maximum(delta,0).sum();harm=np.maximum(-delta,0).sum()
                feats.append(f[c]);targets.append([ben,harm,a[1]-y[1]]);ident.append([i,j,k,c])
    return np.asarray(feats).reshape(-1,79),np.asarray(targets).reshape(-1,3),np.asarray(ident).reshape(-1,4)
def data(s,r):
 global days,pars,starts
 dest=D/f'candidate_{s}_{r}.npz'
 if dest.exists():return dict(np.load(dest))
 z=np.load(D/f'cohort_{s}_{r}.npz');days=z['day'];pars=choose(s,r);starts=offer_starts(s,r,len(days))
 with mp.get_context('fork').Pool(int(os.environ.get('WORKERS',4)),initializer=init_worker,initargs=(r,)) as pool:
    groups=list(pool.imap(collect,range(len(days)),chunksize=3))
 arr={k:np.concatenate(w) for k,w in zip(('x','y','ids'),zip(*groups))}
 np.savez_compressed(dest,**{k:v.astype('i4' if k=='ids' else 'f4') for k,v in arr.items()});print('candidates',s,r,len(arr['x']),flush=True);return arr
def candidate_best(id,val,th):
 first=np.r_[True,(id[1:,:3]!=id[:-1,:3]).any(1)];at=np.flatnonzero(first);last=np.r_[at[1:],len(id)]
 pos=np.array([i+np.argmax(val[i:j]) for i,j in zip(at,last)]);return pos,val[pos]>th
def fit(r):
    tr=data(0,r);cal=data(2,r);x,y,ids=[tr[k] for k in ('x','y','ids')];mu=np.zeros(90);sd=np.ones(90);mu[:79]=x.mean(0);sd[:79]=np.maximum(x.std(0),1e-3)
    xx=np.clip((x-mu[:79])/sd[:79],-1e3,1e3);wt=np.zeros((16,90))
    benefit,harm,cost=y.T
    base=list(range(67));wall=list(range(51));graph=base+list(range(67,75));shuf=base+[70,71,72,75];nophase=base+[70,71,72,73,74];nofeed=base+[67,68,69,73,74]
    # The time-order finite difference uses the independently measured total change of unmet demand.
    net=benefit-harm
    rng=np.random.default_rng([29377,r]);swap=np.arange(len(x))
    # Independent future from the same underlying case (where the same ordered local candidate exists).
    lookup={tuple(row):i for i,row in enumerate(ids)};fallback=0
    for i,(pi,ca,k,c) in enumerate(ids):
        ix=lookup.get((pi,ca,1-k,c))
        if ix is None:ix=rng.integers(len(x));fallback+=1
        swap[i]=ix
    for j,(ix,v) in enumerate([(wall,net),(base,net),(base,benefit),(base,harm),(wall,benefit),(wall,harm),(base,harm[swap]),(base,net-.1*cost),(graph,benefit),(graph,harm),(shuf,benefit),(shuf,harm),(nophase,benefit),(nophase,harm),(nofeed,benefit),(nofeed,harm)]):
        m=Ridge(alpha=30).fit(xx[:,ix],v);wt[j,ix]=m.coef_;wt[j,79]=m.intercept_
    np.savez(D/f'heads_{r}.npz',weights=wt,center=mu,scale=sd)
    xc=(cal['x']-mu[:79])/sd[:79];pred=xc@wt[:,:79].T+wt[:,79];B=np.maximum(0,pred[:,2])-np.maximum(0,pred[:,3]);pos,take=candidate_best(cal['ids'],B,0);goal=take.mean();harmrate=np.mean(take*(cal['y'][pos,1]>.1))
    ix,dummy=candidate_best(cal['ids'],pred[:,1],0);v=pred[ix,1];h=cal['y'][ix,1]
    thresholds=np.unique(np.quantile(v,np.arange(101)/100));t1=float(np.quantile(v,1-goal));t2=min(thresholds,key=lambda t:abs(np.mean((v>t)&(h>.1))-harmrate))
    (D/f'thresholds_{r}.json').write_text(json.dumps(dict(A_directRate=t1,A_directHarm=float(t2),cal_n=len(v),desired_offer_rate=float(goal),desired_harm=float(harmrate),independent_future_fallback=fallback),indent=2))
if __name__=='__main__':
 for r in (0,1):fit(r)
