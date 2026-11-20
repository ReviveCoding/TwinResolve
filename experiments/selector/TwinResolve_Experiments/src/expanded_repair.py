"""After primary testing, expand one-block repair actions and launch a separate holdout."""
import sys,json,multiprocessing as mp,time
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits
source,sample,work,out=map(Path,sys.argv[1:5]);sys.path.insert(0,str(source/'src'))
import bank
from common import interval
SEEDS=[17,43,97];LAM=[0,1,4,12,32]
s0=.5170001133166202;s1=.7346364154035145
menu={'joint_base':[s0]*4,'zero':[0]*4}
for group,vec in {'joint':[1,1,1,1],'H':[1,1,0,0],'P':[0,0,1,1],'D':[1,0,0,0],'R':[0,1,0,0],'E':[0,0,1,0],'L':[0,0,0,1],'D_L':[1,0,0,1],'R_E':[0,1,1,0]}.items():
 for scale in [.35,s1,1.,1.25]:
    menu[group+f'@{scale:.3f}']=(scale*np.array(vec)).tolist()
names=list(menu);scale=np.array(list(menu.values()));masks={'joint_strength':[i for i,k in enumerate(names) if k in ['joint_base','zero'] or k.startswith('joint@')], 'original_route':[0]+[i for i,k in enumerate(names) if k in ['H@0.735','P@0.735']],'fixed_scale':[0]+[i for i,k in enumerate(names) if k.endswith('@0.735')], 'all':list(range(len(names)))}
def one(t):
 split,g,*override=t;namespace=override[0] if override else 52199318;z=['train','dev','cal','test','stress'].index(split);stress=z==4;nfuture=8 if z==0 else 16
 feats=[];pars=[];config=[]
 for j in range(8):
    rng=np.random.default_rng([namespace,z,g,j,0]);types=bank.REF if z>=3 else bank.ID;h,p=types[(g*8+j)%len(types)];sh,sp=rng.integers(1,4,2);reg=(g+j)%3
    hist=[bank.fleet(rng,h,p,sh,sp,reg,stress) for _ in range(7)]
    x,orig,_=bank.signals(rng,hist,stress);feats.append(x);pars.append(orig);config.append((h,p,sh,sp,reg))
 order=np.random.default_rng([namespace,z,g,99]).permutation(8);feats=np.asarray(feats)
 scores=feats[:,0,3]+feats[:,0,4];q=np.zeros(8,int);q[np.argsort(-scores,kind='stable')[:4]]=1
 xx=[];ys=[];single=[]
 for j in order:
    x=feats[j,q[j]];tmpl=np.array([.55*x[6]+.45*x[5],.55*x[9]+.45*x[10],np.log(np.clip(x[16]/.9,.33,1.12)),x[15]])
    par=np.column_stack([np.clip(tmpl*scale,[-.7,-.6,-1,0],[.6,.6,.11,3]),np.full(len(names),stress)])
    np.testing.assert_allclose(par[0],pars[j][q[j],1,4],atol=1e-12)
    un,inv=np.unique(par.round(10),axis=0,return_inverse=True);res=[]
    for k in range(nfuture):
        r=np.random.default_rng([namespace,z,g,j,1,k]);day=bank.fleet(r,*config[j],stress)
        res.append(bank.replay(day,un)[inv])
    ys.append(np.mean(res,axis=0));single.append(res[0]);xx.append(np.r_[x,q[j]])
 return g,np.array(xx),np.array(ys),np.array(single)
def generate(pool,s,n):
 path=work/('expanded_'+s+'.npz')
 if not path.exists():
    results=sorted(pool.imap_unordered(one,[(s,g) for g in range(n)]))
    np.savez_compressed(path,x=np.stack([z[1] for z in results]),y=np.stack([z[2] for z in results]),first=np.stack([z[3] for z in results]))
 return np.load(path)
def pred(models,d):
 x=d['x'];return np.stack([m.predict(x.reshape(-1,x.shape[-1])).reshape(len(x),8,len(names),2) for m in models])
def evaluate(preds,d,sub,lam,first=False):
 y=d['first' if first else 'y'];gp=np.arange(len(y))[:,None];case=np.arange(8)[None,:]
 choices=np.asarray(sub)[np.argmax(preds[...,sub,0]+lam*preds[...,sub,1],axis=-1)]
 return np.stack([y[gp,case,ch].mean(axis=1) for ch in choices]).mean(0),choices
def main():
 ready=all((work/('expanded_'+s+'.npz')).is_file() for s in ('train','dev','cal','test','stress'))
 with (nullcontext(None) if ready else mp.get_context('fork').Pool(4,initializer=bank.init,initargs=(str(sample),))) as pool:
    tr=generate(pool,'train',256);dev=generate(pool,'dev',64);cal=generate(pool,'cal',64);models=[]
    y=tr['y'];delta=y[:,:,0,None,:2]-y[...,:2];x=tr['x']
    for seed in SEEDS:
        ids=np.random.default_rng(seed).choice(len(x),len(x),replace=True)
        models.append(ExtraTreesRegressor(n_estimators=56,min_samples_leaf=18,max_features=.85,random_state=seed,n_jobs=1).fit(x[ids].reshape(-1,x.shape[-1]),delta[ids].reshape(-1,2*len(names))))
    prd=pred(models,dev);prc=pred(models,cal);locks={};cand=[]
    for key,sub in masks.items():
        vv=[]
        for lam in LAM:
            d,_=evaluate(prd,dev,sub,lam);c,_=evaluate(prc,cal,sub,lam)
            hi=interval(c[:,1]-cal['y'][:,:,0,1].mean(1))[2];g=(dev['y'][:,:,0,0].mean(1)-d[:,0]).mean();vv.append((lam,hi,g));cand.append((key,lam,hi,g))
        ok=[r for r in vv if r[1]<=.02];locks[key]=max(ok,key=lambda r:r[2])[0] if ok else None
    (out/'expanded_lock.json').write_text(json.dumps({'names':names,'coefficients':menu,'lambdas':locks,'selected_before_test_generation':True},indent=2))
    pd.DataFrame(cand,columns='menu lambda cost_hi_cal gain_dev'.split()).to_csv(out/'expanded_dev.csv',index=False)
    rows=[];panelrows=[];frequencies=[]
    for split,n in [('test',128),('stress',32)]:
        d=generate(pool,split,n);preds=pred(models,d)
        for first in [False,True]:
            y=d['first' if first else 'y'];table={'joint_base':y[:,:,0].mean(1)}
            for key,sub in masks.items():
                lam=locks[key]; zz,act=evaluate(preds,d,sub if lam is not None else [0],lam or 0,first);table[key]=zz
                if not first:
                    for i,count in enumerate(np.bincount(act.ravel(),minlength=len(names))):frequencies.append((split,key,names[i],count))
            if not first:
                for key,sub in masks.items():
                    table['oracle_'+key]=np.stack([y[g,np.arange(8),np.array(sub)[y[g][:,sub,0].argmin(1)]].mean(0) for g in range(n)])
            for key,m in table.items():
                for g,row in enumerate(m):panelrows.append((split,int(first),key,g,*row))
                for base in (['joint_base','joint_strength','original_route'] if key=='all' else ['joint_base']):
                    v=table[base]-m;rows.append((split,int(first),key,base,m[:,0].mean(),*interval(v[:,0]),*interval(-v[:,1]),int(m[:,4].max())))
    pd.DataFrame(rows,columns='split first menu baseline unmet gain lo hi cost_add cost_lo cost_hi violations'.split()).to_csv(out/'expanded_effects.csv',index=False)
    pd.DataFrame(panelrows,columns='split first menu panel unmet cost met peak violations solves'.split()).to_csv(out/'expanded_panels.csv.gz',index=False)
    pd.DataFrame(frequencies,columns='split menu action count'.split()).to_csv(out/'expanded_action_frequency.csv',index=False)
if __name__=='__main__':
 with threadpool_limits(limits=1):main()
