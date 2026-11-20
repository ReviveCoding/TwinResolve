"""Budgeted value learning, locked development choices, and independent paired policy evaluation."""
import argparse,hashlib,itertools,json,math,time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from common import ROOT,OUT,interval
from original_experiment import allocate
SEEDS=[17,43,97]; UNITS=np.array([0,1,1,2])
PARAMS=[0.,1.,4.,12.]
SIMPLE=['uniform_joint','learning_progress','high_uncertainty','high_loss']
def trees(seed):return ExtraTreesRegressor(n_estimators=42,min_samples_leaf=20,max_features=.85,n_jobs=1,random_state=seed)
def read(name,bankdir):
    with np.load(bankdir/(name+'.npz')) as z:return {k:z[k] for k in z.files}
def flatten(a):return a.reshape(-1,*a.shape[2:])
def train(bank,seed):
    xx=flatten(bank['x']);y=flatten(bank['y'])[:,:,1,:4,:2]
    raw=y[:,0,0,None,None,:]-y
    size=len(xx);groups=np.arange(size)//8
    gen=np.random.default_rng(seed); sample=gen.choice(size//8,size//8,replace=True)
    ids=(sample[:,None]*8+np.arange(8)).ravel()
    n=len(ids);folds=GroupKFold(4)
    intermediate={}
    post=[]; pre={}
    for view in range(3):
        target=raw[:,view].reshape(size,8)
        learners=trees(seed+view*73).fit(xx[ids,view],target[ids])
        post.append(learners)
        ob=np.zeros((n,4,2))
        for a,b in folds.split(ids,groups=groups[ids]):
            ob[b]=trees(seed+37+view).fit(xx[ids[a],view],target[ids[a]]).predict(xx[ids[b],view]).reshape(-1,4,2)
        intermediate[view]=ob
    for penalty in PARAMS:
        target=np.zeros((n,3))
        for view in range(3):
            gain=intermediate[view][...,0]+penalty*intermediate[view][...,1]
            best=np.argmax(gain,axis=1)
            realized=raw[ids,view,best]
            target[:,view]=realized[:,0]+penalty*realized[:,1]
        # Before the decision to observe, only view zero is accessible.
        pre[penalty]=trees(seed+101).fit(xx[ids,0],target[:,1:]-target[:,0,None])
    return post,pre
def view_and_action(model,x,penalty,blind=False,noquery=False):
    n=len(x);xx=flatten(x);post,pre=model
    pred=np.stack([m.predict(xx[:,j]).reshape(n,8,4,2) for j,m in enumerate(post)],axis=2)
    extra=pre[penalty].predict(xx[:,0]).reshape(n,8,2)
    top=extra.max(2); which=1+extra.argmax(2)
    views=np.zeros((n,8),int)
    if not noquery:
        for i in range(n):
            rank=np.argsort(-top[i],kind='stable')[:4]; rank=rank[top[i,rank]>0]
            views[i,rank]=which[i,rank]
    seen=views.copy()
    if blind:seen[seen==2]=0
    cases=np.broadcast_to(np.arange(8),(n,8));groups=np.arange(n)[:,None]
    values=pred[groups,cases,seen]
    action=np.stack([allocate(row,8) for row in values[...,0]+penalty*values[...,1]])
    return views,seen,action
def evaluate(model,bank,penalty,seed,first=False,simple=True):
    x=bank['x']; y=bank['first' if first else 'y']; n=len(x)
    groups=np.arange(n)[:,None]; cases=np.broadcast_to(np.arange(8),(n,8))
    v,seen,a=view_and_action(model,x,penalty)
    def joint(ac):return np.choose(ac,[0,4,4,3])
    def pack(which,h,ac):return y[groups,cases,which,h,ac].mean(1)
    v0=np.zeros_like(v); ones=np.ones_like(a)
    v_blind,s_blind,a_blind=view_and_action(model,x,penalty,blind=True)
    _,_,a_none=view_and_action(model,x,penalty,noquery=True)
    out={'selective':pack(seen,1,a),'matched_joint':pack(seen,1,joint(a)),'matched_old_joint':pack(seen,0,joint(a)),
        'legacy_matched_selective':pack(seen,0,a),'same_shrinkage_selective':pack(seen,1,np.choose(a,[0,5,6,3])),
        'probe_blinded':pack(s_blind,1,a_blind),'no_query_learned':pack(v0,1,a_none),'no_repair':pack(v0,0,v0),
        'uniform_joint':pack(v0,1,ones*4),'old_uniform_joint':pack(v0,0,ones*4)}
    if simple:
        for name,score in {'learning_progress':abs(x[:,:,0,0])+abs(x[:,:,0,1])+abs(x[:,:,0,2]),
                            'high_uncertainty':x[:,:,0,3]+x[:,:,0,4],
                            'high_loss':-x[:,:,0,0]+x[:,:,0,1]-x[:,:,0,2]}.items():
            rank=np.argsort(-score,axis=1,kind='stable')[:,:4];ac=v0.copy();np.put_along_axis(ac,rank,3,axis=1)
            out[name]=pack(v0,1,ac)
    assert (np.sum(v!=0,axis=1)<=4).all() and (np.sum(UNITS[a],axis=1)<=8).all()
    audit=np.column_stack([(v!=0).sum(1),(v==2).sum(1),UNITS[a].sum(1),
                            np.where(v==2,(bank['probe'][:,:,0]-bank['probe'][:,:,1]),0).sum(1),
                            ((a==1)|(a==2)).sum(1)])
    return out,audit
def meanseed(results):
    return {k:np.mean([x[0][k] for x in results],axis=0) for k in results[0][0]}
def compare(out,name,baseline):
    a=out[name];b=out[baseline]
    return [*interval(b[:,0]-a[:,0]),*interval(a[:,1]-b[:,1]),int(np.max(a[:,4])),*interval(a[:,2]-b[:,2])]
def run(stage,bankdir):
    trainbank=read('train',bankdir); t=time.perf_counter()
    models=[train(trainbank,s) for s in SEEDS]
    elapsed=time.perf_counter()-t
    lockpath=OUT/'controller_lock.json'
    if stage=='lock':
        cal=read('calibration',bankdir);dev=read('development',bankdir)
        candidates=[]
        for lam in PARAMS:
            o=meanseed([evaluate(m,cal,lam,s) for m,s in zip(models,SEEDS)])
            score=compare(o,'selective','matched_joint');candidates.append([lam,*score[:6]])
        allowed=[row for row in candidates if row[6]<=.02]
        lam=max(allowed,key=lambda z:z[1])[0] if allowed else min(candidates,key=lambda z:z[6])[0]
        o=meanseed([evaluate(m,dev,lam,s) for m,s in zip(models,SEEDS)])
        sd=float(np.std(o['matched_joint'][:,0]-o['selective'][:,0],ddof=1))
        simple=min(SIMPLE,key=lambda k:o[k][:,0].mean())
        test_size=min(256,max(128,8*math.ceil((1.96*sd/.025)**2/8)))
        lockpath.write_text(json.dumps(dict(lam=lam,cal_candidates=candidates,dev_SD=sd,test_panels=test_size,
                                            strong_simple=simple,dev_simple={k:float(o[k][:,0].mean()) for k in SIMPLE},
                                            train_time_s=elapsed),indent=2))
        print('Size locked',test_size,'panels; simple',simple,flush=True);return
    lock=json.loads(lockpath.read_text());lam=lock['lam'];results=[];effects=[];aud=[];panel_rows=[];seg=[]
    for part in ['confirmation','stress']:
        bank=read(part,bankdir)
        if part=='confirmation':assert len(bank['x'])==lock['test_panels']
        for draw in ['mean','first']:
            rr=[evaluate(m,bank,lam,s,first=draw=='first') for m,s in zip(models,SEEDS)]
            out=meanseed(rr)
            for name,mat in out.items():
                results.append([part,draw,name,len(mat),*mat.mean(0)])
                for p,row in enumerate(mat):panel_rows.append([part,draw,name,p,*row])
            strong=lock['strong_simple']
            for name,comp in [('selective','matched_joint'),('matched_joint','matched_old_joint'),('selective',strong),
                              ('matched_joint',strong),('selective','no_repair'),('selective','probe_blinded'),
                              ('selective','no_query_learned'),('same_shrinkage_selective','matched_joint'),('uniform_joint','old_uniform_joint')]:
                effects.append([part,draw,name,comp,*compare(out,name,comp)])
            for s,(_,counts) in zip(SEEDS,rr):
                aud.append([part,draw,s,*counts.mean(0),max(counts[:,0]),max(counts[:,2])])
        # Slices preserve the panel as the uncertainty unit.
        n=len(bank['x']);gp=np.arange(n)[:,None];ii=np.broadcast_to(np.arange(8),(n,8));Y=bank['y']
        dd=[]
        for m in models:
            _,v,ac=view_and_action(m,bank['x'],lam)
            dd.append(Y[gp,ii,v,1,np.choose(ac,[0,4,4,3]),0]-Y[gp,ii,v,1,ac,0])
        d=np.mean(dd,axis=0);meta=bank['meta']
        for h,p in [(1,2),(2,3),(3,1)]:
            for rg in [-1,0,1,2] if h==2 else [-1]:
                mask=(meta[:,:,0]==h)&(meta[:,:,1]==p)
                if rg>=0:mask &= meta[:,:,4]==rg
                counts=mask.sum(1); pm=np.divide((d*mask).sum(1),counts,out=np.zeros(n),where=counts>0)
                seg.append([part,h,p,rg,mask.sum(),*interval(pm,weights=counts)])
    pd.DataFrame(results,columns=['split','days','method','panels','unmet','cost','met_fraction','peak_kW','violations','solves']).to_csv(OUT/'T8_summary.csv',index=False)
    pd.DataFrame(effects,columns=['split','days','method','baseline','gain','lo','hi','cost_add','cost_lo','cost_hi','max_viol','met_gain','met_lo','met_hi']).to_csv(OUT/'T8_contrasts.csv',index=False)
    pd.DataFrame(panel_rows,columns=['split','days','method','panel','unmet','cost','met_fraction','peak_kW','violations','solves']).to_csv(OUT/'T8_panels.csv.gz',index=False)
    pd.DataFrame(aud,columns=['split','days','seed','queries','physical_queries','blocks','extra_support_kWh_per_panel','single_block_cases','max_queries','max_blocks']).to_csv(OUT/'T8_budget.csv',index=False)
    pd.DataFrame(seg,columns=['split','h','p','arrival_factor','cases','gain','lo','hi']).to_csv(OUT/'T8_strata.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['lock','score']);p.add_argument('bankdir',type=Path);args=p.parse_args()
    with threadpool_limits(limits=1):run(args.stage,args.bankdir)
