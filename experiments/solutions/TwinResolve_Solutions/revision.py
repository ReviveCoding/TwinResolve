import json
import sys
import zlib
import numpy as np
import pandas as pd
from scipy.optimize import linprog
import bankrun as br
import kernel as k
import policy as p

DEST=k.DATA/"revision"
CFG=json.loads((k.ROOT/"revision_protocol.json").read_text())

def constrained(yfit,ydev,budget,service,harm):
    mats=[];bounds=[];objective=[]
    for y in [yfit,ydev]:
        m=y.mean((0,1));a=m[p.IDX];v=m[br.NAMES.index(p.B)]
        for ref in p.ORIG:
            mats.append(a[:,1]-m[br.NAMES.index(ref),1]);bounds.append(budget)
        mats.extend([v[2]-a[:,2],a[:,9]]);bounds.extend([-service/100,harm])
        objective.append(a[:,0])
    r=linprog(np.mean(objective,axis=0),A_ub=mats,b_ub=bounds,A_eq=np.ones((1,len(p.OPTIONS))),b_eq=[1],bounds=(0,1),method="highs")
    return r.x if r.success else None

def expand(weights,d):
    return sum(value*d[name] for name,value in weights.items() if value>1e-12)

def spec():
    yfit,_=p.data("fit");ydev,xd=p.data("development");ycal,xc=p.data("calibration")
    mods=p.predictors();first=json.loads((k.DATA/"policy_lock.json").read_text())
    d,_=p.all_policies(ydev,xd,mods);c,_=p.all_policies(ycal,xc,mods);ws=p.weights(len(xc))
    cal={name:a.mean(1) for name,a in c.items()};dev={name:a.mean(1) for name,a in d.items()}
    proposals={}
    for b in CFG["cost_budgets_fit"]:
        for s in CFG["service_floors_pp"]:
            for h in CFG["harm_means"]:
                coef=constrained(yfit,ydev,b,s,h)
                if coef is not None:proposals[f"robust_{b}_{s}_{h}"]={r:float(v) for r,v in zip(p.OPTIONS,coef) if v>1e-10}
    f=first["families"]["conditional_selector"]
    for base in [p.T,"v2|h4q4"]:
        for src in ["training_fixed_mix",f]:
            for w in CFG["contextual_probability"]:
                proposals[f"blend_{src}_{base}_{w}"]={src:w,base:1-w}
    results=[]
    for name,coef in proposals.items():
        y=expand(coef,cal);diag=p.assessment({**{r:cal[r] for r in p.REFS},name:y},name,ws)
        penalty=diag["excess"]+max(0,diag["max_cost_upper"]-.0185)/.02+max(0,diag["harm_upper_pct"]-17.5)/5
        gain=(dev[p.T][:,0]-expand(coef,dev)[:,0]).mean()
        results.append(dict(name=name,penalty=penalty,dev_gain=gain,**diag))
    f=pd.DataFrame(results).sort_values(["penalty","dev_gain","name"],ascending=[True,False,True])
    chosen={"primary":f.iloc[0]["name"]}
    for family,mask in [("robust",f.name.str.startswith("robust_")),("fixed_blend",f.name.str.startswith("blend_training")),
                        ("conditional_blend",f.name.str.startswith("blend_learn"))]:
        chosen[family]=f[mask].iloc[0]["name"]
    DEST.mkdir(exist_ok=True)
    (DEST/"lock.json").write_text(json.dumps({"chosen":chosen,"actions":{name:proposals[name] for name in dict.fromkeys(chosen.values())},
                                              "screened":len(f),"passed_buffer":int((f.penalty<1e-12).sum())},indent=2))
    f.to_csv(DEST/"selection.csv",index=False);print(chosen,flush=True)

def generate():
    assert (DEST/"lock.json").is_file()
    br.P["namespace"]=CFG["namespace"];br.SPLITS.update(CFG["splits"]);k.DATA=DEST
    br.run(["confirmation","stress"])

def eval_results():
    m=p.predictors();wprior=m[1]
    lk=json.loads((DEST/"lock.json").read_text());results=[];screens=[];spread=[];panels=[];matches=[]
    for split in ["confirmation","stress"]:
        z=np.load(DEST/f"bank_{split}.npz");x,y=z["x"],z["scores"];n=len(x);w=p.weights(n,10000);full,acts=p.all_policies(y,x,m)
        ix,ji=np.arange(n)[:,None],np.arange(8)[None,:];refs={r:full[r].mean(1) for r in p.REFS}
        for name,coefs in lk["actions"].items():
            rr=np.random.default_rng([77291,int(split=="stress"),zlib.crc32(name.encode())])
            joint=np.zeros((n,8,len(p.OPTIONS)))
            for arm,coef in coefs.items():
                if arm=="training_fixed_mix":joint+=coef*wprior
                elif arm in acts:joint[ix,ji,acts[arm]]+=coef
                else:joint[:,:,p.OPTIONS.index(arm)]+=coef
            np.testing.assert_allclose(joint.sum(-1),1,atol=1e-8)
            cy=y[:,:,p.IDX];exact=(joint[:,:,:,None]*cy).sum(2);cumulative=joint.cumsum(-1);cumulative[:,:,-1]=1
            permuted=sum((np.roll(joint,off,axis=1)[:,:,:,None]*cy).sum(2) for off in range(8))/8
            ref=permuted.mean(1);exp=exact.mean(1)
            matches.append([split,name,*p.ci(ref[:,0]-exp[:,0],w),*p.ci(exp[:,1]-ref[:,1],w)])
            reps=[]
            for rep in range(24):
                ids=(cumulative<rr.random((n,8,1))).sum(-1)
                picked=cy[ix,ji,ids].mean(1);reps.append(picked)
                spread.append([split,name,rep,(refs[p.B][:,0]-picked[:,0]).mean(),(picked[:,1]-refs[p.U][:,1]).mean()])
            for how,a in [("expected",exp),("sampled24",np.mean(reps,axis=0))]:
                gs=p.assessment({**refs,name:a},name,w)
                screens.append(dict(split=split,method=name,evaluation=how,**gs))
                for idx,row in enumerate(a):
                    panels.append([split,name,how,idx,*row])
                for ref,b in {**refs,"training_fixed_mix":full["training_fixed_mix"].mean(1)}.items():
                    results.append([split,name,how,ref,a[:,0].mean(),b[:,0].mean(),*p.ci(b[:,0]-a[:,0],w),
                                    *p.ci(a[:,1]-b[:,1],w),*p.ci(100*(a[:,2]-b[:,2]),w),*p.ci(100*a[:,9],w),a[:,10].mean(),a[:,4].max()])
    pd.DataFrame(results,columns="split method evaluation reference unmet base_unmet gain lo hi extra_cost cost_lo cost_hi service_pp service_lo service_hi harm_pct harm_lo harm_hi tail_harm violations".split()).to_csv(DEST/"effects.csv",index=False)
    pd.DataFrame(screens).to_csv(DEST/"decisions.csv",index=False)
    pd.DataFrame(spread,columns="split method assignment_seed gain_vs_v2 cost_vs_uniform".split()).to_csv(DEST/"assignment.csv",index=False)
    pd.DataFrame(panels,columns=["split","method","evaluation","panel",*br.METRICS]).to_csv(DEST/"panels.csv.gz",index=False)
    pd.DataFrame(matches,columns="split method gain_vs_same_frequencies lo hi cost_add cost_lo cost_hi".split()).to_csv(DEST/"frequency_control.csv",index=False)

if __name__=="__main__":
    {"lock":spec,"run":generate,"report":eval_results}[sys.argv[1]]()
