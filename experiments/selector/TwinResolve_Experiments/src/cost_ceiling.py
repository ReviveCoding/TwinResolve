"""Cost-constrained hindsight ceiling and one-day vs fifteen-day transfer at a fixed evaluation action set."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
work,out=map(Path,sys.argv[1:]);cfg=json.loads((out/'expanded_lock.json').read_text());names=cfg['names']
sets={'all':np.arange(len(names)),'joint_strength':[i for i,k in enumerate(names) if k in ['joint_base','zero'] or k.startswith('joint@')],'original_route':[0]+[i for i,k in enumerate(names) if k in ['H@0.735','P@0.735']]}
def solve(g,c,limit):
 def bound(l):return limit*l+np.max(g-l*c,axis=1).mean()
 res=minimize_scalar(bound,bounds=(0,1024),method='bounded',options={'xatol':1e-11});l=min([0.,float(res.x),1024.],key=bound)
 # Bisection separately finds a feasible deterministic action set just to either side of the linear-program kink.
 take=lambda z:np.argmax(g-z*c,axis=1);idx=np.arange(len(g));lo=0.;hi=1024.
 if c[idx,take(0)].mean()<=limit:lfeas=0.
 else:
    for _ in range(65):
        mid=(lo+hi)/2
        if c[idx,take(mid)].mean()>limit:lo=mid
        else:hi=mid
    lfeas=hi+1e-10
 act=take(lfeas);ach=g[idx,act].mean();cost=c[idx,act].mean();up=bound(l);assert cost<=limit+1e-7 and ach<=up+1e-8
 return up,ach,cost,l,act
rows=[];trans=[]
for split in ['test','stress']:
 z=np.load(work/('expanded_'+split+'.npz'));n=len(z['y']);y=z['y'].reshape(n*8,len(names),6);f=z['first'].reshape(y.shape);rest=(16*y-f)/15
 for label,sub in sets.items():
    for cap in [0,.01,.02,.03,.05]:
        m=y[:,sub];g=m[:,0,None,0]-m[:,:,0];c=m[:,:,1]-m[:,0,None,1]
        up,lb,cost,l,act=solve(g,c,cap);rows.append((split,label,cap,up,lb,up-lb,cost,l,n))
    if label=='all':
        for t,e,mark in [(f,rest,'one_to_fifteen'),(rest,f,'fifteen_to_one')]:
            t=t[:,sub];e=e[:,sub];g=t[:,0,None,0]-t[:,:,0];c=t[:,:,1]-t[:,0,None,1]
            _,_,_,_,act=solve(g,c,.02);i=np.arange(len(act));gain=e[:,0,0]-e[i,act,0];extra=e[i,act,1]-e[:,0,1]
            trans.append((split,mark,float(gain.mean()),float(extra.mean())))
pd.DataFrame(rows,columns='split menu cost_cap optimistic_upper feasible_hindsight gap_to_exact feasible_cost dual_lambda panels'.split()).to_csv(out/'cost_constrained_ceiling.csv',index=False)
pd.DataFrame(trans,columns='split transfer heldout_gain heldout_cost'.split()).to_csv(out/'oracle_future_transfer.csv',index=False)
