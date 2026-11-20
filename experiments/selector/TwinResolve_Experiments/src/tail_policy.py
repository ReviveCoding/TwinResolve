"""Exploratory risk frontier with one-block joint fallback and fixed views and allocations."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits
source,fresh,vehicles,full,out=map(Path,sys.argv[1:]);sys.path.insert(0,str(source/'src'))
from common import interval
rng=np.random.default_rng(23654);seeds=[17,43,97];actions=[1,2,4];lam=[0,.01,.025,.05,.10,.25,.50,1]
tr=np.load(source/'banks/train.npz')['x'];gaps=np.load(full/'train.npz')['gaps'][:,:,:,0]
# group,case,future,view,arm,vehicle. Pair each arm to the joint repair under the same purchased view.
delta=gaps-gaps[:,:,:,:,[4],:];cart=np.transpose(delta,(0,1,3,4,2,5)).reshape(len(tr),8,3,7,-1)
pos=np.maximum(cart,0);k=int(np.ceil(cart.shape[-1]*.1));cv=np.partition(pos,-k,axis=-1)[...,-k:].mean(-1)
targets=np.stack([-cart.mean(-1),cv],axis=-1);ch=pd.read_csv(out/'choices.csv.gz')
rows=[];points=[]
with threadpool_limits(limits=1):
    for split in ['confirmation','stress']:
        b=np.load(fresh/(split+'.npz'));x=b['x'];veh=np.load(vehicles/(split+'.npz'))['gaps'];y=b['y'];n=len(x)
        group=np.arange(n)[:,None];case=np.arange(8)[None,:]
        models_out={l:[] for l in lam};deltas={l:[] for l in lam}
        for seed in seeds:
            rec=ch[(ch.split==split)&(ch.seed==seed)&(ch.arm=='Q1A1R1')].sort_values(['panel','case'])
            view=rec['view'].to_numpy().reshape(n,8);blocks=rec.blocks.to_numpy().reshape(n,8);base=np.choose(blocks,[0,4,3]);j=group[:,:,None];i=case[:,:,None];days=np.arange(16)[None,None,:]
            yh=y[group,case,view,1,base];vh=veh[j,i,days,0,view[:,:,None],base[:,:,None]]
            sampled=np.random.default_rng(seed).choice(len(tr),len(tr),replace=True);scores=np.zeros((n,8,3,2))
            for v in range(3):
                f=tr[sampled,:,v].reshape(-1,tr.shape[-1]);t=targets[sampled,:,v][:,:,actions,:].reshape(-1,6)
                model=ExtraTreesRegressor(n_estimators=48,min_samples_leaf=20,max_features=.85,random_state=seed+120+v,n_jobs=1).fit(f,t)
                select=view==v
                if select.any():scores[select]=model.predict(x[:,:,v][select]).reshape(-1,3,2)
            for l in lam:
                a=np.where(blocks==1,np.array(actions)[(scores[...,0]-l*scores[...,1]).argmax(-1)],base)
                pol=y[group,case,view,1,a];vpol=veh[j,i,days,0,view[:,:,None],a[:,:,None]];dd=vpol-vh
                metrics=np.column_stack(((yh[...,0]-pol[...,0]).mean(1),(pol[...,1]-yh[...,1]).mean(1),np.max(pol[...,4],axis=1),(a==base).mean(1)))
                models_out[l].append(metrics);deltas[l].append(dd)
        for l in lam:
            m=np.mean(models_out[l],axis=0);d=np.stack(deltas[l]);h=np.maximum(d,0);flat=h.reshape(-1);k=int(np.ceil(.1*len(flat)))
            rows.append((split,l,*interval(m[:,0]),*interval(m[:,1]),m[:,2].max(),m[:,3].mean(),(d>1e-6).mean(),np.partition(flat,-k)[-k:].mean()))
            points.extend((split,l,i,*r) for i,r in enumerate(m))
pd.DataFrame(rows,columns='split penalty gain lo hi cost_add cost_lo cost_hi max_violation same_arm harmed_fraction worst10_harm'.split()).to_csv(out/'tail_policy.csv',index=False)
pd.DataFrame(points,columns='split penalty panel gain cost_add max_violation same_arm'.split()).to_csv(out/'tail_policy_panels.csv.gz',index=False)
