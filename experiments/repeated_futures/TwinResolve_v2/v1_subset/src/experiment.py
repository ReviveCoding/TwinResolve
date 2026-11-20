"""Case-local head adaptation, paired simulator bank, and budgeted policy comparison."""
import argparse
import ctypes
import hashlib
import json
import multiprocessing as mp
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor,HistGradientBoostingClassifier
from sklearn.metrics import f1_score,log_loss
from sklearn.model_selection import GroupKFold
from scipy.optimize import minimize_scalar
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
SIMLIB=ROOT/'cache/dispatch.so'
REF=[(1,2),(2,3),(3,1)]
ID=[(h,p) for h in range(4) for p in range(4) if (h,p) not in REF]
SPLITS={'train':256,'dev':32,'cal':32,'ood':64,'id':32}
N=8
ACTIONS=[(0,0),(32,0),(0,32),(32,32),(16,16)]
UNITS=np.array([0,1,1,2])
SEEDS=[17,43,97]

def compile_native():
    source=ROOT/'src/dispatch.cpp'
    if not SIMLIB.exists() or source.stat().st_mtime>SIMLIB.stat().st_mtime:
        subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared',str(source),'-o',str(SIMLIB)],check=True)

def init_worker():
    global native,cal,maps
    native=ctypes.CDLL(str(SIMLIB));ptr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    native.replay.argtypes=[ptr,ctypes.c_int,ptr,ctypes.c_int,ptr];native.replay.restype=None
    cal=pd.read_csv(ROOT/'evidence/simulation_calibration.csv').to_numpy(float)
    b=np.clip((cal[:,0]//3).astype(int),0,7)
    maps=[]
    for i in range(8):
        g=cal[b==i];g=g if len(g)>=8 else cal
        maps.append([np.median(g[:,2]),np.median(g[:,3])])
    maps=np.array(maps)

def simulate(rows,parameters):
    r=np.ascontiguousarray(rows,dtype=np.float64)
    theta=np.ascontiguousarray(parameters,dtype=np.float64)
    o=np.empty((len(theta),6))
    native.replay(r,len(r),theta,len(theta),o)
    return o

def day(rng,h,p,sevh,sevp):
    s=cal[rng.integers(len(cal),size=N)]
    hour=np.clip(s[:,0]+rng.normal(0,.16,N),3,21)
    bd=np.clip(s[:,2],35,850)
    br=np.clip(s[:,3],3,55)
    sched=np.clip(.46*bd+.54*maps[(hour//3).astype(int),0]+rng.normal(0,34,N),45,720)
    requested=np.clip(.45*br+.55*maps[(hour//3).astype(int),1]+rng.normal(0,1.8,N),3,55)
    shift=[0,30,60,90][sevh] if h==2 else 0
    true_d=np.maximum(25,bd-([0,15,30,60][sevh] if h==1 else .65*shift))
    true_r=np.clip(br*([1,1.1,1.25,1.4][sevh] if h==3 else 1),2,72)
    arr=np.clip(np.round(hour*12+shift/5),0,276).astype(int)
    end=arr+np.clip(np.round(true_d/5),5,180).astype(int)
    base=rng.choice([24.,32.],N,p=[.22,.78])
    vcap=base*rng.uniform(.85,1.,N)*([1,.9,.75,.6][sevp] if p==1 else 1)
    taper=np.clip(rng.normal(.82,.025,N)-([0,.05,.1,.15][sevp] if p==2 else 0),.55,.92)
    delay=sevp if p==3 else 0
    soc=rng.uniform(.25,.60,N);phase=rng.permutation(np.arange(N)%3)
    return np.column_stack([arr,end,sched/5,true_r,requested,base,vcap,taper,np.full(N,delay),soc,phase])

def support_signals(rng,days):
    a=np.concatenate(days)
    stay=np.log(np.maximum(1,a[:,1]-a[:,0])/a[:,2])
    req=np.log(a[:,3]/a[:,4])
    # Historical metered currents under a fixed logged policy, including start/step responses.
    soc=rng.uniform(.4,.98,len(a));pil=rng.choice([8.,16.,24.,32.],len(a))
    prev=rng.choice([0.,8.,16.,24.,32.],len(a))
    cap=a[:,6]*np.where(soc<=a[:,7],1,np.maximum(.1,(np.maximum(0,1-soc)/(1-a[:,7]))**1.35))
    effective=np.where(a[:,8]>0,np.minimum(pil,prev),pil)
    amps=np.minimum(effective,cap);nom=np.minimum(pil,a[:,5])
    electrical=np.log(np.clip((amps+.8)/(nom+.8),.15,1.1)) - np.log(.90)
    delivered=np.minimum(a[:,3],(a[:,1]-a[:,0])*np.minimum(a[:,6],21)*208/12000)
    burden=(np.maximum(0,a[:,4]-delivered)/np.maximum(a[:,4],2))
    idx=rng.permutation(len(a));base=idx[:6];hh=idx[6:32];pp=idx[24:53]
    def stats(x,sub):return [float(np.mean(x[sub])),float(np.std(x[sub]))]
    x=np.array(stats(stay,base)+stats(req,base)+stats(electrical,base)+stats(burden,idx)+
               [np.mean(a[:,0])/288,np.std(a[:,0])/288,float(np.mean(a[:,4]))/35,np.std(a[:,4])/35])
    arr=[]
    for obs in range(3):
        hb=np.r_[base,hh] if obs==1 else base;pb=np.r_[base,pp] if obs==2 else base
        obsfeat=np.r_[x,stats(stay,hb),stats(req,hb),stats(electrical,pb)]
        # Per-case full-batch gradient updates of offset heads with weak zero-centred ridge.
        target=np.array([np.mean(stay[hb]),np.mean(req[hb]),np.mean(electrical[pb])])
        arr.append((obsfeat,target))
    return arr

def offsets(target,sh,sp):
    th=np.zeros(3)
    for _ in range(sh):th[:2]-=.047*(th[:2]-target[:2]+.12*th[:2])
    for _ in range(sp):th[2]-=.047*(th[2]-target[2]+.12*th[2])
    return np.clip(th,[-.7,-.6,-1.0],[.6,.6,.11])

def generate_panel(arg):
    split,g=arg;chunk=list(SPLITS).index(split);rng=np.random.default_rng(np.random.SeedSequence([20261119,chunk,g]))
    xs=[];ys=[];labels=[]; metadata=[]
    for j in range(8):
        choices=REF if split=='ood' else ID
        ii=(g*8+j)%len(choices)
        # The group is randomly permuted at scoring; labels never enter model inputs.
        h,p=choices[ii];sh,sp=rng.integers(1,4,2)
        history=[day(rng,h,p,sh,sp) for _ in range(7)]
        query=day(rng,h,p,sh,sp)
        obs=support_signals(rng,history)
        theta=np.array([offsets(target,hsteps,psteps) for _,target in obs for hsteps,psteps in ACTIONS])
        un,inv=np.unique(np.round(theta,11),axis=0,return_inverse=True)
        scored=simulate(query,un)[inv].reshape(3,len(ACTIONS),6)
        xs.append(np.stack([f for f,_ in obs]));ys.append(scored)
        labels.append((h>0)+2*int(p>0));metadata.append((h,p,int(sh),int(sp)))
    order=rng.permutation(8)
    return split,g,np.array(xs)[order],np.array(ys)[order],np.array(labels)[order],np.array(metadata)[order]

def bank(workers):
    compile_native();parts={s:[None]*n for s,n in SPLITS.items()};start=time.perf_counter()
    tasks=[(s,g) for s,n in SPLITS.items() for g in range(n)]
    with mp.get_context('fork').Pool(workers,initializer=init_worker) as pool:
        for i,(s,g,x,y,z,meta) in enumerate(pool.imap_unordered(generate_panel,tasks,chunksize=1)):
            parts[s][g]=(x,y,z,meta)
            if (i+1)%32==0:print('paired panel bank',i+1,'/',len(tasks),'elapsed',round(time.perf_counter()-start),flush=True)
    out={}
    for s,items in parts.items():
        for k,label in enumerate(['x','y','l','meta']):out[s+'_'+label]=np.stack([row[k] for row in items])
    np.savez_compressed(ROOT/'cache/paired_bank.npz',**out)
    (ROOT/'evidence/bank_time.json').write_text(json.dumps({'seconds':time.perf_counter()-start,'workers':workers,'panels':len(tasks),'vehicles_each':N,'source_sha256':hashlib.sha256((ROOT/'evidence/simulation_calibration.csv').read_bytes()).hexdigest()}))

def reg(seed):return HistGradientBoostingRegressor(max_iter=65,max_leaf_nodes=12,l2_regularization=4,min_samples_leaf=30,early_stopping=False,random_state=seed)

def build_policy(X,Y,L,seed,calX,calL):
    rng=np.random.default_rng(seed);n=len(X);sample=rng.choice(n,n,replace=True)
    x=X.reshape(-1,3,X.shape[-1]); y=Y.reshape(-1,3,len(ACTIONS),6); l=L.ravel()
    indices=(sample[:,None]*8+np.arange(8)[None,:]).ravel()
    predictors=[];probes=[];value=[];temperatures=[]
    gains=y[:,0,0,0,None,None]-y[:,:,:4,0]
    for view in range(3):
        per=[]
        for a in range(1,4):
            m=reg(seed+view*5+a);m.fit(x[indices,view],gains[indices,view,a]);per.append(m)
        predictors.append(per)
        cls=HistGradientBoostingClassifier(max_iter=60,max_leaf_nodes=12,l2_regularization=3,early_stopping=False,random_state=seed)
        cls.fit(x[indices,view],l[indices]);probes.append(cls)
        probs=np.log(np.clip(cls.predict_proba(calX.reshape(-1,3,x.shape[-1])[:,view]),1e-8,1))
        def objective(logt):
            logits=probs/np.exp(logt);logits-=logits.max(1,keepdims=True)
            return np.mean(np.log(np.exp(logits).sum(1))-logits[np.arange(len(logits)),calL.ravel()])
        temperatures.append(float(np.exp(minimize_scalar(objective,bounds=(-2,2),method='bounded').x)))
    # Out-of-group value-of-information targets. Only development-independent train labels enter.
    folds=GroupKFold(n_splits=3);groups=np.arange(len(x))//8
    selected=np.unique(indices)
    oof=np.zeros((len(x),3))
    for left,right in folds.split(selected,groups=groups[selected]):
        trainidx=selected[left];valid=selected[right]
        for view in range(3):
            pred=[]
            for a in range(1,4):
                m=reg(seed+a);m.fit(x[trainidx,view],gains[trainidx,view,a]);pred.append(m.predict(x[valid,view])/UNITS[a])
            oof[valid,view]=np.maximum(0,np.max(pred,axis=0))
    for view in (1,2):
        m=reg(seed+view);m.fit(x[indices,0],oof[indices,view]-oof[indices,0]);value.append(m)
    from sklearn.tree import DecisionTreeRegressor
    progress=[]
    for view in range(3):
        # Historical improvement per optimization block in shallow, interpretable residual strata.
        h=DecisionTreeRegressor(max_depth=3,min_samples_leaf=70,random_state=seed)
        h.fit(x[indices,view,:],gains[indices,view,1:]/UNITS[1:])
        progress.append(h)
    return predictors,probes,value,temperatures,progress

def estimates(models,x):
    p,cls,v,temp,hist=models;n,nc,views,nf=x.shape;a=x.reshape(-1,3,nf)
    gain=np.zeros((len(a),3,4));prob=np.empty((len(a),3,4))
    for k in range(3):
        for j in range(3):gain[:,k,j+1]=p[k][j].predict(a[:,k])
        z=cls[k].predict_proba(a[:,k])**(1/temp[k]);prob[:,k]=z/z.sum(1,keepdims=True)
    voi=np.stack([m.predict(a[:,0]) for m in v],axis=1)
    progress=np.zeros_like(gain)
    for k in range(3):progress[:,k,1:]=hist[k].predict(a[:,k])*UNITS[1:]
    return gain.reshape(n,nc,3,4),prob.reshape(n,nc,3,4),voi.reshape(n,nc,2),progress.reshape(n,nc,3,4)

def allocate(values,B):
    # Multiple-choice knapsack, including the zero-cost no-update action.
    dp=np.full((9,B+1),-np.inf);choice=np.zeros((9,B+1),np.int8);dp[0,:]=0
    for i in range(8):
        dp[i+1]=dp[i]
        for a in (1,2,3):
            c=UNITS[a]
            if c>B:continue
            score=dp[i,:B+1-c]+values[i,a]
            better=score>dp[i+1,c:]+1e-12
            dp[i+1,c:][better]=score[better];choice[i+1,c:][better]=a
    out=np.zeros(8,dtype=int);b=B
    for i in range(8,0,-1):
        out[i-1]=choice[i,b];b-=UNITS[out[i-1]]
    return out

def bootstrap(d):
    rng=np.random.default_rng(263);ind=rng.integers(0,len(d),(2000,len(d)))
    return [float(d.mean()),*map(float,np.quantile(d[ind].mean(1),[.025,.975]))]

def oracle(losses,B,Q):
    # The retrospective bound knows all potential outcomes, hidden from deployable policies.
    d=np.zeros((B+1,Q+1));choices=[]
    for i in range(8):
        nxt=d.copy();pick=np.zeros_like(d,dtype=np.int16)
        for probe in range(3):
            q=int(probe>0)
            for act in (1,2,3):
                c=UNITS[act]
                if q>Q or c>B:continue
                z=d[:B+1-c,:Q+1-q]+losses[i,0,0]-losses[i,probe,act]
                mask=z>nxt[c:,q:]+1e-12
                nxt[c:,q:][mask]=z[mask];pick[c:,q:][mask]=4*probe+act
        choices.append(pick);d=nxt
    op=np.zeros(8,dtype=int);ac=np.zeros(8,dtype=int)
    for i in range(7,-1,-1):
        v=choices[i][B,Q];op[i],ac[i]=divmod(v,4);B-=UNITS[ac[i]];Q-=int(op[i]>0)
    return op,ac

def policy_eval(bank):
    outputs=[];cases=[];diag=[];start=time.perf_counter();ids=np.arange(8)
    for seed in SEEDS:
        models=build_policy(bank['train_x'],bank['train_y'],bank['train_l'],seed,bank['cal_x'],bank['cal_l'])
        for split in ('dev','ood','id'):
            x=bank[split+'_x'];y=bank[split+'_y'];lab=bank[split+'_l'];gain,prob,voi,lp=estimates(models,x)
            for g in range(len(x)):
                rng=np.random.default_rng([263,seed,list(SPLITS).index(split),g])
                rank=rng.permutation(8);rtype=rng.integers(1,3,8);rval=rng.uniform(.1,1,(8,4));rval[:,0]=0
                for mult in (.5,1.,2.):
                    B=int(8*mult);Q=min(8,int(4*mult));vo=np.zeros(8,dtype=int)
                    best=voi[g].max(1)
                    for j in np.argsort(-best)[:Q]:
                        if best[j]>0:vo[j]=1+np.argmax(voi[g,j])
                    rnd=np.zeros(8,dtype=int);rnd[rank[:Q]]=rtype[rank[:Q]]
                    rv=gain[g,ids,vo].copy();prop=allocate(rv,B)
                    arm=[]
                    arm.append(('no_repair',np.zeros(8,int),np.zeros(8,int)))
                    arm.append(('uniform',rnd,allocate(rval,B)))
                    # Features 12: mean stay residual, 13: sd, 14: mean request, 15: sd, 16: mean electrical, 17: sd.
                    base=x[g,:,0];obs_loss=np.zeros(8,int);hi=abs(base[:,12])+abs(base[:,14]);pi=abs(base[:,16])
                    for j in np.argsort(-np.maximum(hi,pi))[:Q]:obs_loss[j]=1 if hi[j]>=pi[j] else 2
                    v=x[g,ids,obs_loss];hg=np.abs(v[:,12])+np.abs(v[:,14]);pg=np.abs(v[:,16])
                    arm.append(('high_loss',obs_loss,allocate(np.column_stack([np.zeros(8),hg,pg,.65*(hg+pg)]),B)))
                    obs_u=np.zeros(8,int);hs=base[:,13]+base[:,15];ps=base[:,17]
                    for j in np.argsort(-np.maximum(hs,ps))[:Q]:obs_u[j]=1 if hs[j]>=ps[j] else 2
                    v=x[g,ids,obs_u];hv=v[:,13]+v[:,15];pv=v[:,17]
                    arm.append(('high_uncertainty',obs_u,allocate(np.column_stack([np.zeros(8),hv,pv,.65*(hv+pv)]),B)))
                    arm.append(('learning_progress',rnd,allocate(lp[g,ids,rnd],B)))
                    arm.append(('no_extra_observation',np.zeros(8,int),allocate(gain[g,:,0],B)))
                    maxobs=int((vo>0).sum());same_r=np.zeros(8,int);same_r[rank[:maxobs]]=rtype[rank[:maxobs]]
                    arm.append(('random_observation',same_r,allocate(gain[g,ids,same_r],B)))
                    arm.append(('same_info_joint',vo,np.where((prop==1)|(prop==2),4,prop)))
                    arm.append(('TwinResolve',vo,prop))
                    oq,oa=oracle(y[g,:,:,0:4,0],B,Q);arm.append(('hindsight_oracle',oq,oa))
                    for name,ob,ac in arm:
                        scored=y[g,ids,ob,ac];steps=np.choose(ac,[0,1,1,2,1])
                        assert int(steps.sum())<=B and (ob>0).sum()<=Q
                        outputs.append([seed,split,g,mult,name,*scored.mean(0),int((ob>0).sum()),int(steps.sum())])
                        if mult==1 and split in ('ood','id') and name in ('same_info_joint','TwinResolve'):
                            for j in range(8):
                                cases.append([seed,split,g,j,name,int(ob[j]),int(ac[j]),int(bank[split+'_meta'][g,j,0]),int(bank[split+'_meta'][g,j,1]),*scored[j,:5]])
                    if mult==1:
                        diag.extend([[seed,split,g,int(lab[g,j]),int(np.argmax(prob[g,j,0])),int(np.argmax(prob[g,j,vo[j]]))] for j in range(8)])
        print('selector seed',seed,'done in',round(time.perf_counter()-start),'s',flush=True)
    names=['seed','split','group','budget','arm','unmet_kwh','cost_usd','fulfillment','peak_kw','violations','mpc_solves','queries','blocks']
    frame=pd.DataFrame(outputs,columns=names);frame.to_csv(ROOT/'results/sim_panels.csv.gz',index=False)
    pd.DataFrame(cases,columns=['seed','split','group','case','arm','probe','action','h','p','unmet','cost','fulfill','peak','viols']).to_csv(ROOT/'results/sim_cases.csv.gz',index=False)
    frame.groupby(['split','budget','arm'])[names[5:]].mean().to_csv(ROOT/'results/sim_summary.csv')
    out={}
    for split in ('ood','id'):
        for mult in (.5,1.,2.):
            d=frame[(frame.split==split)&(frame.budget==mult)].groupby(['group','arm'])[names[5:]].mean()
            t=d.xs('TwinResolve',level=1);j=d.xs('same_info_joint',level=1)
            out[f'{split}_{mult}']={'unmet_delta':bootstrap((j.unmet_kwh-t.unmet_kwh).to_numpy()),'cost_increase':bootstrap((t.cost_usd-j.cost_usd).to_numpy()),'violation_means':float(t.violations.sum()),'seeds':{}}
            for seed in SEEDS:
                z=frame[(frame.seed==seed)&(frame.split==split)&(frame.budget==mult)].groupby('arm').unmet_kwh.mean()
                out[f'{split}_{mult}']['seeds'][str(seed)]=float(z['same_info_joint']-z.TwinResolve)
    checks=pd.DataFrame(diag,columns=['seed','split','group','label','before','after'])
    out['diagnosis']={s:[f1_score(z.label,z.before,average='macro',labels=[0,1,2,3],zero_division=0),f1_score(z.label,z.after,average='macro',labels=[0,1,2,3],zero_division=0)] for s,z in checks.groupby('split')}
    out['policy_seconds']=time.perf_counter()-start
    (ROOT/'results/sim_primary.json').write_text(json.dumps(out,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['bank','score','one']);p.add_argument('--workers',type=int,default=6);args=p.parse_args()
    with threadpool_limits(limits=1):
        if args.command=='bank':bank(args.workers)
        elif args.command=='score':policy_eval(np.load(ROOT/'cache/paired_bank.npz'))
        else:
            compile_native();init_worker();t=time.perf_counter();out=generate_panel(('train',0));print(out[2].shape,out[3].shape,time.perf_counter()-t)
