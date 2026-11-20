"""Train the archived repair models and obtain matched per-case outcomes for prospective policy selection."""
import json
import multiprocessing as mp
import os
import sys

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
import kernel as k
import control

P=json.loads((k.ROOT/"protocol.json").read_text())
SPLITS=P["splits"]
SEEDS=P["model_seeds"]
MODES=["v2","menu","matched","uniform","fixedH","strength","DRE","noquery","blind","learnH","late","timely"]
FULL_RULES=list(k.RULES)
ANCHORS=["n4","n6","h4q4","h6q6","h6_mix","h6_finish"]
ARMS=[(m,r) for m in MODES for r in (FULL_RULES if m in ["v2","menu"] else ANCHORS)]
NAMES=[m+"|"+r for m,r in ARMS]
METRICS=["unmet","cost","service","peak","violation","solves","recovered","displaced","helped","harmed","tail_harm","first_changed"]


def load_models():
    base=control.read("train",k.OLD/"banks")
    legacy=[control.train(base,s) for s in SEEDS]
    lam=json.loads((k.OLD/"outputs/controller_lock.json").read_text())["lam"]
    old=json.loads((k.ARCH/"results/expanded_lock.json").read_text())
    names=old["names"]
    mat=np.array([old["coefficients"][n] for n in names])
    Z=np.load(k.ARCH/"inputs/expanded/expanded_train.npz")
    x,y=Z["x"],Z["y"];v=y[:,:,0,None,:2]-y[...,:2]
    models=[]
    for seed in SEEDS:
        idx=np.random.default_rng(seed).choice(len(x),len(x),replace=True)
        m=ExtraTreesRegressor(n_estimators=56,min_samples_leaf=18,max_features=.85,random_state=seed,n_jobs=1)
        models.append(m.fit(x[idx].reshape(-1,x.shape[-1]),v[idx].reshape(-1,len(names)*2)))
    return legacy,lam,models,names,mat,old["lambdas"]


def history(job):
    split,g=job;code=SPLITS[split][0];stress=split=="stress"
    feats=[];pars=[];meta=[]
    types=k.simulate.bank.REF if split in ["confirmation","stress"] else k.simulate.bank.ID
    for j in range(8):
        rng=np.random.default_rng([P["namespace"],code,g,j,0])
        h,p=types[(8*g+j)%len(types)];sh,sp=rng.integers(1,4,2);reg=(g+j)%3
        config=(h,p,sh,sp,reg)
        hist=[k.simulate.bank.fleet(rng,*config,stress) for _ in range(7)]
        x,b,_=k.simulate.bank.signals(rng,hist,stress)
        feats.append(x);pars.append(b);meta.append(config)
    return g,np.array(feats),np.array(pars),np.array(meta)


def choose4(values):
    out=np.zeros(values.shape,dtype=int)
    chosen=np.argsort(-values,axis=1,kind="stable")[:,:4]
    np.put_along_axis(out,chosen,1,axis=1)
    return out


def routes(split,x,t,models):
    legacy,lam,experts,names,scale,lams=models
    n=len(x);ii,jj=np.arange(n)[:,None],np.arange(8)[None,:]
    fixed=choose4(x[:,:,0,3]+x[:,:,0,4])
    rng=np.random.default_rng([P["namespace"],SPLITS[split][0],995])
    chance=np.where(rng.random((n,8))<.5,.25,.85)
    delivered=rng.random((n,8))<chance
    baseq=np.zeros_like(fixed)
    needmap={"joint_base":"","zero":"","joint":"","H":"DR","P":"EL","D_L":"DL","R_E":"RE"}
    dre=[i for i,name in enumerate(names) if "L" not in needmap.get(name.split("@")[0],name.split("@")[0])]
    jstrength=[i for i,name in enumerate(names) if name in ["joint_base","zero"] or name.startswith("joint@")]
    cube=[];audit=[]
    for seed,old,tree in zip(SEEDS,legacy,experts):
        _,v,a=control.view_and_action(old,x,lam)
        direct=old[1][lam].predict(x[:,:,0].reshape(-1,x.shape[-1])).reshape(n,8,2)[:,:,0]
        learned=choose4(direct)
        # ETA is known before ordering; successful delivery is revealed only afterwards.
        eta=choose4((direct-direct.min(axis=1,keepdims=True)+1e-5)*chance)
        observed={"menu":fixed,"fixedH":fixed,"strength":fixed,"DRE":fixed,"noquery":baseq,
                  "blind":baseq,"learnH":learned,"late":learned*delivered,"timely":eta*delivered}
        theta={"v2":t[ii,jj,v,1,a],"matched":t[ii,jj,v,1,np.choose(a,[0,4,4,3])],"uniform":t[:,:,0,1,4]}
        for view in [baseq,fixed,learned,learned*delivered,eta*delivered]:
            f=x[ii,jj,view]
            inputs=np.concatenate([f,view[:,:,None]],axis=2)
            pr=tree.predict(inputs.reshape(n*8,-1)).reshape(n,8,len(names),2)
            templ=np.stack([.55*f[:,:,6]+.45*f[:,:,5],.55*f[:,:,9]+.45*f[:,:,10],
                            np.log(np.clip(f[:,:,16]/.9,.33,1.12)),f[:,:,15]],axis=-1)
            for name,z in observed.items():
                if name in theta or not np.array_equal(z,view):continue
                inds=jstrength if name=="strength" else dre if name=="DRE" else list(range(len(names)))
                trade=lams["joint_strength"] if name=="strength" else lams["all"]
                ac=(np.full(view.shape,names.index("H@0.735")) if name=="fixedH" else
                    np.asarray(inds)[(pr[...,inds,0]+trade*pr[...,inds,1]).argmax(-1)])
                raw=np.clip(templ*scale[ac],[-.7,-.6,-1,0],[.6,.6,.11,3])
                theta[name]=np.concatenate([raw,np.full((n,8,1),float(split=="stress"))],axis=-1)
        cube.append(np.stack([theta[m] for m in MODES],axis=2))
        for mode,requests,arrived in [("menu",fixed,fixed),("noquery",baseq,baseq),("blind",fixed,baseq),
               ("learnH",learned,learned),("late",learned,learned*delivered),("timely",eta,eta*delivered)]:
            audit.append([split,seed,mode,int(requests.sum()),int(arrived.sum()),n*8])
    return np.stack(cube,axis=2),audit


def dispatch_case(job):
    split,g,theta,meta=job;code,_,futures=SPLITS[split];rows=[]
    for j in range(8):
        groups={}
        for h in [4,6]:
            selected=[(idx,MODES.index(mode),rule) for idx,(mode,rule) in enumerate(ARMS) if k.RULES[rule][0]==h]
            p=np.array([[k.spec(seed[m],rule) for _,m,rule in selected] for seed in theta[j]])
            un,inv=np.unique(p.reshape(-1,p.shape[-1]).round(10),axis=0,return_inverse=True)
            groups[h]=(un,inv.reshape(3,len(selected)),[i for i,_,_ in selected])
        sm=np.zeros((len(ARMS),len(METRICS)));losses=[]
        for future in range(futures):
            rng=np.random.default_rng([P["namespace"],code,g,j,1,future])
            fleet=k.simulate.bank.fleet(rng,*meta[j],split=="stress");dow=rng.integers(7);nv=len(fleet)
            out=np.empty((3,len(ARMS),8+2*nv))
            for h,(pars,ind,pos) in groups.items():
                out[:,pos,:]=k.score(fleet,pars,dow,h)[ind]
            energy=out[:,:,8:8+nv];cmd=out[:,:,8+nv:];base=NAMES.index("v2|n4")
            d=energy-energy[:,base:base+1];assert out[:,:,4].max()==0
            np.testing.assert_allclose((fleet[:,3]-energy).mean(-1),out[:,:,0],atol=1e-7)
            sm[:,:6]+=out[:,:,:6].mean(0)
            for col,values in enumerate([np.maximum(d,0),np.maximum(-d,0),d>.1,d<-.1],6):
                sm[:,col]+=values.mean(axis=(0,2))
            sm[:,11]+=(cmd!=cmd[:,base:base+1]).mean(axis=(0,2))
            losses.append(np.maximum(-d,0).transpose(1,0,2).reshape(len(ARMS),-1))
        sm/=futures;loss=np.concatenate(losses,axis=1);tail=int(np.ceil(loss.shape[1]*.1))
        sm[:,10]=np.partition(loss,-tail,axis=1)[:,-tail:].mean(1)
        rows.append(sm)
    return g,np.array(rows)


def run(stages):
    k.build();k.init();models=load_models()
    import pandas as pd
    for name in stages:
        _,n,_=SPLITS[name]
        with mp.get_context("fork").Pool(int(os.environ.get("TWIN_WORKERS",5)),initializer=k.init) as pool:
            hist=sorted(pool.imap_unordered(history,[(name,i) for i in range(n)]))
            x,t,m=(np.stack([a[q] for a in hist]) for q in [1,2,3])
            theta,audit=routes(name,x,t,models)
            out=sorted(pool.imap_unordered(dispatch_case,[(name,i,theta[i],m[i]) for i in range(n)]))
        np.savez_compressed(k.DATA/f"bank_{name}.npz",scores=np.stack([v for _,v in out]),x=x[:,:,0],meta=m,arms=NAMES,metrics=METRICS)
        pd.DataFrame(audit,columns="split seed mode purchased read cases".split()).to_csv(k.DATA/f"query_{name}.csv",index=False)
        print(name,n,"panels and",len(ARMS),"arms",flush=True)


if __name__=="__main__":
    argv=sys.argv[1:]
    if any(s in ["confirmation","stress"] for s in argv) and not (k.DATA/"policy_lock.json").exists():
        raise RuntimeError("Select on development and calibration first")
    run(argv)
