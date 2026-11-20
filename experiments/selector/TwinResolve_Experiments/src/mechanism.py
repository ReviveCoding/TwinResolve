"""Low-rank physical interventions compared with a predictive readout positive control."""
import sys,warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(sys.argv[1])/'src'));from patching import data
from common import interval
out=Path(sys.argv[2]);rows=[]
with threadpool_limits(limits=1):
 x,d,y,yd,lev,_=data(4096,920411,False);a,b,z,zz,_,assigned=data(1536,920412,True);truth=zz-z
 ridge=Ridge(alpha=2).fit(np.c_[x,d,d-x],yd-y);pr=ridge.predict(np.c_[a,b,b-a])
 errs={};out0=[]
 for seed in [17,43,97]:
    scaler=StandardScaler().fit(x);m=MLPRegressor(hidden_layer_sizes=(40,24),alpha=.002,batch_size=128,learning_rate_init=.003,max_iter=160,random_state=seed,tol=1e-6,n_iter_no_change=25)
    with warnings.catch_warnings():warnings.simplefilter('ignore');m.fit(scaler.transform(x),y/32)
    def hidden(z):
        v=scaler.transform(z)
        for w,o in zip(m.coefs_[:-1],m.intercepts_[:-1]):v=np.maximum(0,v@w+o)
        return v
    hx=hidden(x);diff0=hidden(d)-hx;diff=hidden(b)-hidden(a);head=m.coefs_[-1].ravel()*32
    output=diff@head;pc=np.linalg.svd(diff0,full_matrices=False)[2].T
    physical=Ridge(alpha=3).fit(hx,lev).coef_;physical/=np.linalg.norm(physical)
    rg=np.random.default_rng(seed);random=np.linalg.qr(rg.normal(size=(24,24)))[0]
    preds={'no_change':np.zeros_like(truth),'observable_ridge':pr,'full':output,'physical_one':(diff@physical)*(physical@head),'readout_one':(diff@(head/np.linalg.norm(head)))*np.linalg.norm(head)}
    np.testing.assert_allclose(preds['readout_one'],output,atol=1e-12)
    for k in [1,2,4,8,16]:
        for typ,vec in [('train_PC',pc),('random',random)]:
            V=vec[:,:k];preds[f'{typ}_{k}']=(diff@V)@(V.T@head)
    for key,v in preds.items():errs.setdefault(key,[]).append(abs(v-truth))
 for key,ee in errs.items():
    err=np.mean(ee,0)
    for st,mask in [('all',np.ones(len(err),bool)),('positive',truth>.05),('negative',truth<-.05),('null',abs(truth)<=.05),('large',abs(truth)>.5)]:
        rows.append((key,st,mask.sum(),err[mask].mean(),*interval((abs(pr-truth)-err)[mask])))
 pd.DataFrame(rows,columns='mechanism stratum pairs MAE gain_over_observable_ridge lo hi'.split()).to_csv(out/'mechanism_rank.csv',index=False)
 print('completed',len(errs),flush=True)
