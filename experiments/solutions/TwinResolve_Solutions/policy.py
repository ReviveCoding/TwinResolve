"""Fit and select without using test cases. Inspect inference at the level of paired panels."""
import json
import sys
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from sklearn.ensemble import ExtraTreesRegressor
import bankrun as br
import kernel as k

B="v2|n4"; U="uniform|n4"; J="matched|n4"; N="v2|n6"; T="v2|h6q6"
REFS=[B,U,J,N,T]
OPTIONS=[name for name in br.NAMES if name.split("|")[0] in ("v2","menu")]
IDX=np.array([br.NAMES.index(s) for s in OPTIONS])
ORIG=[B,U,J]

def data(split):
    z=np.load(k.DATA/f"bank_{split}.npz")
    assert z["arms"].tolist()==br.NAMES
    return z["scores"],z["x"]

def weights(n,count=4000):
    rand=np.random.default_rng(41133)
    return rand.multinomial(n,np.full(n,1/n),size=count)/n

def ci(x,w):
    return [float(x.mean()),*map(float,np.quantile(w@x,[.025,.975]))]

def predictors():
    y,x=data("fit");r=y[:,:,br.NAMES.index(B)];a=y[:,:,IDX]
    target=np.stack([r[:,:,None,0]-a[...,0],a[...,1]-r[:,:,None,1],a[...,2]-r[:,:,None,2],a[...,9]],axis=-1)
    mods=[]
    for seed in br.SEEDS:
        sample=np.random.default_rng(seed+331).choice(len(x),len(x),replace=True)
        mods.append(ExtraTreesRegressor(n_estimators=64,min_samples_leaf=18,max_features=.85,random_state=seed,n_jobs=1).fit(
            x[sample].reshape(-1,x.shape[-1]),target[sample].reshape(-1,len(OPTIONS)*4)))
    # Fit a static distribution on training cases without using test selection or a context variable.
    m=y.mean(axis=(0,1));xx=m[IDX]
    c=xx[:,0]
    lim=[r[1]+.018 for r in [m[br.NAMES.index(b)] for b in ORIG]]
    control=m[br.NAMES.index(B)]
    fit=linprog(c,A_ub=np.stack([xx[:,1]]*3+[-xx[:,2],xx[:,9]]),b_ub=[*lim,-control[2]+.0015,.175],
                A_eq=np.ones((1,len(OPTIONS))),b_eq=[1],bounds=(0,1),method="highs")
    if not fit.success:raise RuntimeError(fit.message)
    return mods,fit.x

def all_policies(y,x,models):
    mods,mix=models; n=len(x)
    pred=np.mean([m.predict(x.reshape(-1,x.shape[-1])).reshape(n,8,len(OPTIONS),4) for m in mods],axis=0)
    pdict={name:y[:,:,i] for i,name in enumerate(br.NAMES)}
    pdict["training_fixed_mix"]=(y[:,:,IDX]*mix[None,None,:,None]).sum(2)
    acts={}
    g,j=np.arange(n)[:,None],np.arange(8)[None,:]
    for cost in [0,2,5,10,18]:
        for service in [0,3,8]:
            for harm in [0,.45,1.]:
                tag=f"learn_{cost}_{service}_{harm:g}"
                ids=(pred[...,0]-cost*pred[...,1]+service*pred[...,2]-harm*pred[...,3]).argmax(-1)
                acts[tag]=ids
                pdict[tag]=y[g,j,IDX[ids]]
    return pdict,acts

def assessment(panels,key,w):
    a=panels[key];excess=0.;gains=[];uppers=[]
    for ref in ORIG:
        b=panels[ref];g=ci(b[:,0]-a[:,0],w);c=ci(a[:,1]-b[:,1],w)
        gains.append(g[0]);uppers.append(c[2])
        excess+=max(0,.1-g[0])/.1 + max(0,-g[1])/.1 + max(0,c[2]-.02)/.02
    b=panels[B];service=ci(100*(a[:,2]-b[:,2]),w); harm=ci(a[:,9]*100,w)
    strong=[ci(panels[ref][:,0]-a[:,0],w) for ref in [N,T]]
    excess+=sum(max(0.,1e-10-z[1])/.04 for z in strong)+max(0,-.15-service[1])/.5+max(0,harm[2]-18)/5
    orig=bool(min(gains)>=.1 and max(uppers)<=.02 and a[:,4].max()==0 and all(ci(panels[r][:,0]-a[:,0],w)[1]>0 for r in ORIG))
    return dict(excess=float(excess),original=orig,all_pass=bool(orig and min(z[1] for z in strong)>0 and service[1]>=-.15 and harm[2]<=18),
        weakest_gain=float(min(gains)),max_cost_upper=float(max(uppers)),service_lower_pp=service[1],harm_upper_pct=harm[2],strong_lower=float(min(z[1] for z in strong)))

def choose():
    models=predictors(); y,x=data("development"); dev,_=all_policies(y,x,models);z,xx=data("calibration");cal,_=all_policies(z,xx,models)
    cm={s:v.mean(1) for s,v in cal.items()};w=weights(len(z))
    candidates=[s for s in OPTIONS if s not in [B,T,N]]+["training_fixed_mix"]+[s for s in dev if s.startswith("learn_")]
    rows=[]
    for name in candidates:
        measures=assessment(cm,name,w)
        gain=(dev[T][:,:,0]-dev[name][:,:,0]).mean()
        rows.append(dict(name=name,gain_dev_prior=float(gain),**measures))
    frame=pd.DataFrame(rows)
    def best(keys):
        v=frame[frame.name.isin(keys)].sort_values(["excess","gain_dev_prior","name"],ascending=[True,False,True])
        return v.name.iloc[0]
    v2_options=[s for s in candidates if s.startswith("v2|")]
    chosen={"overall":best(candidates),"v2_schedule":best(v2_options),"menu_schedule":best([s for s in candidates if s.startswith("menu|")]),
            "conditional_selector":best([s for s in candidates if s.startswith("learn_")]),
            "finish":best([s for s in v2_options if s.endswith("finish")]),"fixed_quota":best([s for s in v2_options if "q" in s]),
            "uptake":best([s for s in v2_options if s.endswith("uptake")]),"price":best([s for s in v2_options if s.endswith("price")]),
            "room":best([s for s in v2_options if s.endswith("room")]),"urgency":best([s for s in v2_options if s.endswith("urg")])}
    # Fixed mix chosen using calibration expected cost equal to the overall challenger, maximize development gain.
    target=cm[chosen["overall"]][:,1].mean();pairs=[]
    for i,s in enumerate(OPTIONS):
        cs=cm[s][:,1].mean()
        for t in OPTIONS[i:]:
            ct=cm[t][:,1].mean()
            if abs(cs-ct)<1e-12:
                if abs(target-cs)>1e-11:continue
                p=1.
            else:p=(target-ct)/(cs-ct)
            if not -1e-10<=p<=1+1e-10:continue
            energy=(p*dev[s][:,:,0]+(1-p)*dev[t][:,:,0]).mean()
            pairs.append([float(energy),s,t,float(np.clip(p,0,1))])
    best_pair=min(pairs) if pairs else None
    lock={"families":chosen,"training_distribution":dict(zip(OPTIONS,models[1].tolist())),
          "calibration_cost_matched_pair":best_pair,"development_teams":len(dev),"challengers":len(frame)}
    frame.to_csv(k.DATA/"development_screen.csv",index=False)
    (k.DATA/"policy_lock.json").write_text(json.dumps(lock,indent=2))
    print("Locked",chosen,flush=True)

def evaluate():
    models=predictors();lock=json.loads((k.DATA/"policy_lock.json").read_text())
    records=[];guards=[];components=[];freq=[]
    for split in ["confirmation","stress"]:
        y,x=data(split);allp,acts=all_policies(y,x,models); n=len(y);g,j=np.arange(n)[:,None],np.arange(8)[None,:]
        lead=lock["families"]["overall"];chooser=lock["families"]["conditional_selector"];sel=acts[chooser]
        allp["matched_frequency"]=np.mean([y[g,j,IDX[np.roll(sel,rotation,axis=1)]] for rotation in range(8)],axis=0)
        if lock["calibration_cost_matched_pair"]:
            _,s,t,p=lock["calibration_cost_matched_pair"];allp["cal_cost_matched"]=p*allp[s]+(1-p)*allp[t]
        pan={s:v.mean(1) for s,v in allp.items()};w=weights(n,10000)
        targets=list(dict.fromkeys([*br.NAMES,*lock["families"].values(),"training_fixed_mix","matched_frequency","cal_cost_matched"]))
        for name in targets:
            if name not in pan:continue
            a=pan[name]
            guards.append(dict(split=split,name=name,**assessment(pan,name,w)))
            for ref in REFS+([lead] if lead not in REFS else []):
                if name==ref:continue
                b=pan[ref]
                records.append([split,name,ref,n,a[:,0].mean(),b[:,0].mean(),*ci(b[:,0]-a[:,0],w),*ci(a[:,1]-b[:,1],w),
                                *ci(100*(a[:,2]-b[:,2]),w),*ci(100*a[:,9],w),*ci(a[:,10],w),*ci(a[:,3]-b[:,3],w),a[:,4].max(),100*a[:,11].mean()])
        pairs=[(chooser,"matched_frequency"),(lead,"cal_cost_matched"),(lead,"training_fixed_mix")]
        for anchor in br.ANCHORS:
            pairs += [(f"{c}|{anchor}",f"{r}|{anchor}") for c,r in [("menu","fixedH"),("menu","strength"),("menu","DRE"),("menu","noquery"),("blind","noquery"),("learnH","menu"),("late","learnH"),("timely","late")]]
        rt=lock["families"]["v2_schedule"].split("|")[1]
        a,b,c,d=[pan[s] for s in ["v2|h6q6","menu|h6q6","v2|"+rt,"menu|"+rt]]
        for label,vec in [("menu_at_prior_schedule",a[:,0]-b[:,0]),("menu_at_new_schedule",c[:,0]-d[:,0]),
              ("new_schedule_at_v2",a[:,0]-c[:,0]),("new_schedule_at_menu",b[:,0]-d[:,0]),("interaction",(c[:,0]-d[:,0])-(a[:,0]-b[:,0]))]:
            components.append([split,label,"factorial",*ci(vec,w),None,None,None])
        for s,t in pairs:
            if s not in pan or t not in pan:continue
            a,b=pan[s],pan[t]
            components.append([split,s,t,*ci(b[:,0]-a[:,0],w),*ci(a[:,1]-b[:,1],w)])
        for i,count in enumerate(np.bincount(sel.ravel(),minlength=len(OPTIONS))):
            if count:freq.append([split,chooser,OPTIONS[i],int(count)])
        np.savez_compressed(k.DATA/f"selected_{split}.npz",arms=list(dict.fromkeys([*REFS,*lock["families"].values(),"matched_frequency","training_fixed_mix"])),
            panels=np.stack([pan[s] for s in dict.fromkeys([*REFS,*lock["families"].values(),"matched_frequency","training_fixed_mix"])]))
    cols="split arm reference panels unmet base_unmet gain lo hi extra_cost cost_lo cost_hi service_pp service_lo service_hi harmed_pct harmed_lo harmed_hi tail_kwh tail_lo tail_hi peak_add peak_lo peak_hi violations first_changed_vs_v2_pct".split()
    pd.DataFrame(records,columns=cols).to_csv(k.DATA/"policy_results.csv",index=False)
    pd.DataFrame(guards).to_csv(k.DATA/"decision_results.csv",index=False)
    pd.DataFrame(components,columns="split candidate reference gain lo hi extra_cost cost_lo cost_hi".split()).to_csv(k.DATA/"component_results.csv",index=False)
    pd.DataFrame(freq,columns="split selector action count".split()).to_csv(k.DATA/"selector_actions.csv",index=False)

if __name__=="__main__":
    choose() if sys.argv[1]=="lock" else evaluate()
