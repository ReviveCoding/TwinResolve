import json
import multiprocessing as mp
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
import kernel as k
import bankrun as br
import policy as p

Q=json.loads((k.ROOT/"query_protocol.json").read_text())
qd=k.DATA/"value"

def worker(task):
    split,g,parameters,meta=task;code,_,days=Q["splits"][split];out=[]
    for j in range(8):
        plans=[]
        for rule in Q["anchors"]:
            a=np.array([[k.spec(s[r],rule) for r in [0,1]] for s in parameters[j]])
            vals,ids=np.unique(a.reshape(-1,a.shape[-1]).round(10),axis=0,return_inverse=True)
            plans.append((vals,ids,k.RULES[rule][0]))
        total=np.zeros((len(plans),2,3))
        for d in range(days):
            rng=np.random.default_rng([Q["namespace"],code,g,j,1,d]);ev=k.simulate.bank.fleet(rng,*meta[j],split=="stress");dow=rng.integers(7)
            for z,(vals,ids,h) in enumerate(plans):
                raw=k.score(ev,vals,dow,h);assert raw[:,4].max()==0
                total[z]+=raw[ids,:3].reshape(3,2,3).mean(0)
        out.append(total/days)
    return g,np.asarray(out)

def generate():
    qd.mkdir(exist_ok=True);k.init();old,lam,trees,names,scales,locks=br.load_models()
    br.P["namespace"]=Q["namespace"];br.SPLITS.update(Q["splits"])
    for split,(code,n,days) in Q["splits"].items():
        with mp.get_context("fork").Pool(int(os.environ.get("TWIN_WORKERS",3)),initializer=k.init) as pool:
            hist=sorted(pool.imap_unordered(br.history,[(split,i) for i in range(n)]));x=np.stack([t[1] for t in hist]);meta=np.stack([t[3] for t in hist])
            params=[];prior=[]
            for (oldseed,tree) in zip(old,trees):
                theta=[]
                for v in [0,1]:
                    f=x[:,:,v];xx=np.concatenate([f,np.full((n,8,1),v)],axis=-1)
                    pred=tree.predict(xx.reshape(-1,xx.shape[-1])).reshape(n,8,len(names),2)
                    sel=(pred[...,0]+locks["all"]*pred[...,1]).argmax(-1)
                    template=np.stack([.55*f[:,:,6]+.45*f[:,:,5],.55*f[:,:,9]+.45*f[:,:,10],np.log(np.clip(f[:,:,16]/.9,.33,1.12)),f[:,:,15]],axis=-1)
                    vpar=np.clip(template*scales[sel],[-.7,-.6,-1,0],[.6,.6,.11,3]);theta.append(np.concatenate([vpar,np.full((n,8,1),float(split=="stress"))],axis=-1))
                params.append(np.stack(theta,axis=2))
                prior.append(oldseed[1][lam].predict(x[:,:,0].reshape(-1,f.shape[-1])).reshape(n,8,2)[:,:,0])
            cube=np.stack(params,axis=2)
            scores=sorted(pool.imap_unordered(worker,[(split,i,cube[i],meta[i]) for i in range(n)]))
        np.savez_compressed(qd/f"{split}.npz",scores=np.stack([a for _,a in scores]),x=x[:,:,0],prior=np.mean(prior,axis=0))

def fit_eval():
    tr=np.load(qd/"fit.npz");scores=tr["scores"];xx=tr["x"];delta=scores[:,:,:,0]-scores[:,:,:,1]
    responses=delta.reshape(-1,len(Q["anchors"])*3)
    model=ExtraTreesRegressor(n_estimators=100,min_samples_leaf=18,max_features=.85,random_state=117,n_jobs=1)
    model.fit(xx.reshape(-1,xx.shape[-1]),responses)
    records=[]
    for split in ["confirmation","stress"]:
        z=np.load(qd/f"{split}.npz");x=z["x"];y=z["scores"];n=len(x);pr=model.predict(x.reshape(-1,x.shape[-1])).reshape(n,8,2,3)
        rng=np.random.default_rng([Q["namespace"],771,int(split=="stress")]);prob=np.where(rng.random((n,8))<.5,.25,.85)
        actual=rng.random((n,8))<prob;rand=rng.random((n,8));w=p.weights(n,5000)
        for qi,rule in enumerate(Q["anchors"]):
            base=y[:,:,qi,0];diff=y[:,:,qi,1]-base
            values={"uniform":rand,"prior_value":z["prior"],"uncertainty":x[:,:,3]+x[:,:,4],
                    "direct":pr[:,:,qi,0],"direct_timely":pr[:,:,qi,0]*prob,"cost_timely":(pr[:,:,qi,0]+4*pr[:,:,qi,1])*prob}
            for budget in Q["budgets"]:
                arms={"no_read":(base.mean(1),np.zeros(n))}
                for name,val in values.items():
                    ix=np.argsort(-val,axis=1,kind="stable")[:,:budget]
                    ids=np.zeros((n,8));np.put_along_axis(ids,ix,1.,axis=1)
                    used=ids*actual;arms[name]=((base+used[:,:,None]*diff).mean(1),used.sum(1))
                for name,(a,consumed) in arms.items():
                    for ref in ["no_read","prior_value","direct"]:
                        if name==ref:continue
                        b=arms[ref][0]
                        records.append([split,rule,budget,name,ref,n,*p.ci(b[:,0]-a[:,0],w),*p.ci(a[:,1]-b[:,1],w),consumed.mean()])
    pd.DataFrame(records,columns="split anchor budget method reference panels gain lo hi extra_cost cost_lo cost_hi replies_per_panel".split()).to_csv(qd/"effects.csv",index=False)

if __name__=="__main__":
    generate();fit_eval()
