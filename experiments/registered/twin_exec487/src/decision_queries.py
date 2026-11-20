"""Learn decision value from paired P1T trajectories; late or absent archive records are masked before query."""
from pathlib import Path
import numpy as np,pandas as pd,json,sys,os,multiprocessing as mp
from sklearn.ensemble import ExtraTreesRegressor
from scipy.special import softmax
import native as nt, fleet_batch as f,grouped_fleet as g
from cohort import NS,LEG,offer_starts
from frozen import choose
import bank,banks4 as b
sys.path.insert(0,str(nt.R/'archive/src'))
from pulse import response,trace
R,D,O=nt.R,nt.D,nt.O
W=np.array([(l,c) for l in range(4) for c in (8,10,12,16,20,24)]);templates={}
for soft in (False,True):
 for typ in (1,2):
    wave=[trace(2,'repeat' if typ==1 else 'contrast',k) for k in (0,1)]
    templates[soft,typ]=np.array([[response(cmd,l,c,soft).sum()-len(cmd)*8 for cmd in wave] for l,c in W])
def archive_inputs(task):
    s,r,i=task;obs=[];available=[]
    for j in range(8):
        typ=(bank.REF if s==3 else bank.ID);h,p=typ[(8*i+j)%len(typ)];rg=np.random.default_rng([NS,s,r,i,j,0]);sh,sp=rg.integers(1,4,2)
        hist=np.concatenate([bank.fleet(rg,h,p,sh,sp,(i+j)%3,bool(r)) for _ in range(7)])
        noise=np.random.default_rng([NS,s,r,i,j,93516]);ix=noise.choice(len(hist),2,replace=False);c=hist[ix]
        behavior=[np.log((c[:,1]-c[:,0])/c[:,2]).mean(),np.log(c[:,3]/c[:,4]).mean()]
        # Same two archived scalar readings in each pulse channel, at the same total issued high current.
        car=hist[noise.integers(len(hist))];level=noise.uniform(.35,.95);cap=car[6]*np.clip(((1-level)/(1-car[7]))**1.35,.1,1);lag=int(car[8]);eps=noise.normal(0,2,2)
        fields=[behavior]
        for scheme in ('repeat','contrast'):
            vals=[]
            for k in (0,1):
                cmd=trace(2,scheme,k);vals.append((response(cmd,lag,cap,bool(r)).sum()-8*len(cmd))+eps[k])
            fields.append(vals)
        obs.append(fields);available.append(noise.random(3)>np.array([.0,.03,.08] if not r else [.10,.25,.40]))
    order=np.random.default_rng([NS,s,r,i,99]).permutation(8)
    return np.array(obs)[order],np.array(available)[order]
def getdata(s,r):
 z=D/f'lookup_inputs_{s}_{r}.npz'
 if z.exists():return dict(np.load(z))
 q=np.load(D/f'cohort_{s}_{r}.npz');x=q['x'];n=len(x)
 with mp.get_context('fork').Pool(3,initializer=bank.init,initargs=(LEG/'input/calibration.csv',)) as pool:records=list(pool.imap(archive_inputs,[(s,r,i) for i in range(n)],chunksize=10))
 obs,mask=map(np.stack,zip(*records));pars=choose(s,r);action=pars['allact'][:,:,0]
 th=b.theta(x.astype('d'),bool(r))[np.arange(n)[:,None],np.arange(8),0,action];coef=np.repeat(th[:,:,None,:],4,axis=2)
 coef[:,:,1,:2]=np.clip(.65*th[:,:,:2]+.35*obs[:,:,0],[-.7,-.6],[.6,.6])
 b0=x[:,:,0];prior=softmax(-.55*(W[:,0]-b0[...,15,None])**2-.5*((W[:,1]-np.clip(18*b0[...,16,None],8,24))/5)**2,axis=-1)
 entropy=[]
 for typ in (1,2):
    mu=templates[False,typ];err=obs[:,:,typ,None,:]-mu[None,None];post=softmax(np.log(prior+1e-30)-.125*(err**2).sum(-1),-1)
    coef[:,:,typ+1,3]=.5*th[:,:,3]+.5*(post@W[:,0]);coef[:,:,typ+1,2]=np.clip(.5*th[:,:,2]+.5*np.log(np.clip((post@np.minimum(W[:,1],16))/16/.9,.33,1.12)),-1,.11)
    # Expected (pre-observation) information surrogate from predictive signal-to-noise, bounded by prior state entropy.
    v=(prior@(mu**2))-(prior@mu)**2;entropy.append(.5*np.log1p(v/4).sum(-1))
 prior_feats=np.c_[b0.reshape(-1,b0.shape[-1]),mask.reshape(-1,3)].reshape(n,8,-1)
 ent=np.stack([np.log1p(30*(b0[...,3]**2+b0[...,4]**2)),*entropy],-1)
 output=dict(coef=coef.astype('f4'),mask=mask,features=prior_feats.astype('f4'),entropy=ent.astype('f4'))
 np.savez_compressed(z,**output);return output
def rollout(i):
 v=np.empty((8,4))
 for j in range(8):
    sums=np.zeros(4)
    for k in (0,1):
        for a in range(4):
            y,_=nt.run(days[i,j,k],params[i,j,a],starts[i,j,k],6,0,1,72,1,1.,(i*8+j)*2+k,12,4,0.)
            sums[a]+=y[0]/2
    v[j]=sums
 return v
def labels(s,r,d):
 global days,params,starts
 path=D/f'lookup_labels_{s}_{r}.npy'
 if path.exists():return np.load(path)
 days=np.load(D/f'cohort_{s}_{r}.npz')['day'];params=np.ascontiguousarray(d['coef'],'d');starts=offer_starts(s,r,len(days))
 with mp.get_context('fork').Pool(int(os.environ.get('WORKERS',3)),initializer=f.worker,initargs=(r,)) as pool:out=np.stack(pool.map(rollout,range(len(days)),chunksize=5))
 np.save(path,out);return out
def selected(v,mask,k,allowed,reg,seed):
 sc=np.where(mask&allowed,v,-np.inf);types=np.argmax(sc,-1);priority=sc.max(-1)
 best=np.argsort(-priority,axis=1,kind='stable')[:,:k];q=np.zeros(types.shape,int)
 sel=np.take_along_axis(types,best,axis=1)+1;sel=np.where(np.isfinite(np.take_along_axis(priority,best,axis=1)),sel,0)
 np.put_along_axis(q,best,sel,axis=1);return q
def main():
 method=['random','stayRequest','forcedCurrent','entropy','fixedType','joint','noContrast'];rows=[]
 for r in (0,1):
    train=getdata(0,r);y=labels(0,r,train);dev=getdata(1,r);vd=labels(1,r,dev)
    mdl=ExtraTreesRegressor(n_estimators=64,max_features=.85,min_samples_leaf=32,n_jobs=1,random_state=18241)
    delta=y[:,:,:1]-y[:,:,1:];mdl.fit(train['features'].reshape(-1,train['features'].shape[-1]),delta.reshape(-1,3))
    def pred(d):return mdl.predict(d['features'].reshape(-1,d['features'].shape[-1])).reshape(d['mask'].shape)
    val=pred(dev);choice=[];n=len(vd)
    for typ in range(3):
        q=selected(val,dev['mask'],4,np.arange(3)==typ,r,1);choice.append(float((vd[:,:,0]-vd[np.arange(n)[:,None],np.arange(8),q]).mean()))
    locked=int(np.argmax(choice));test=getdata(3,r);v=pred(test);n=len(v);idx=(np.arange(n)[:,None],np.arange(8));arms=[];special={}
    for k in [0,2,4]:
      for name in (['none'] if k==0 else method):
        a='Qv2_'+(name if not k else name+'_'+str(k));arms.append(a);allowed=np.ones(3,bool);sc=v.copy()
        if name=='random':sc=np.random.default_rng([NS,3,r,23971]).random(v.shape)
        if name=='stayRequest':allowed=np.array([1,0,0],bool)
        if name=='forcedCurrent':allowed=np.array([0,1,1],bool)
        if name=='fixedType':allowed=np.arange(3)==locked
        if name=='entropy':sc=test['entropy']
        if name=='noContrast':allowed=np.array([1,1,0],bool)
        q=(selected(sc,test['mask'],k,allowed,r,731) if k else np.zeros((n,8),int));special[a]=np.ascontiguousarray(test['coef'][idx[0],idx[1],q],'d')
        counts=np.bincount(q.ravel(),minlength=4);rows.append(dict(reg=r,arm=a,budget=k,panels=n,requested=int((q>0).sum()),returned=int((q>0).sum()),behavior=int(counts[1]),repeat=int(counts[2]),contrast=int(counts[3]),fixedType=locked+1,development_gains=str(choice),unevaluable_missing=int(n*k-(q>0).sum())))
    out=O/f'lookup_budget_{r}.csv';pd.DataFrame(rows)[lambda z:z.reg==r].to_csv(out,index=False)
    origcfg=f.configure_data;origpol=f.policy_info
    def cfg(s,rr,e):origcfg(s,rr,e);f.params.update(special)
    def inf(a):
        if a.startswith('Qv2_'):
            p=list(origpol('P1T'));p[6]=a;return tuple(p)
        return origpol(a)
    f.configure_data=cfg;f.policy_info=inf
    g.run(3,r,'legacy',arms,int(os.environ.get('WORKERS',3)));f.configure_data=origcfg;f.policy_info=origpol
if __name__=='__main__':main()
