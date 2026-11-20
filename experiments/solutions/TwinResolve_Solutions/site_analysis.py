"""Compare counterfactual field replays, then fit a site gate using earlier calendar weeks only."""
import json
import numpy as np
import pandas as pd
from scipy.optimize import linprog
import kernel as k

MET=["unmet","cost","service","peak","violations","first_changed_n4"]
BASE="n4"

def make_data(df):
    data={}
    for key,z in df.groupby(["site","split","target","lag","information"]):
        base=z[z.rule==BASE].sort_values("day")
        days=base.day.to_numpy();week=base.week.to_numpy();n=base.n.to_numpy()
        matrix={}
        for r,g in z.groupby("rule"):
            q=g.set_index("day").reindex(days)
            matrix[r]=q[MET].to_numpy()
            assert np.isfinite(matrix[r]).all()
        data[key]=(days,week,n,matrix)
    return data

def site_fit(site,data,rules):
    mats=[];rhs=[];energies=[]
    for (s,split,target,lag,info),(day,weeks,w,options) in data.items():
        if (s,split,info)!=(site,"cal","reported") or lag=="sampled_slow":continue
        y=np.stack([options[r] for r in rules],axis=1);base=options[BASE]
        groups=np.unique(weeks,return_inverse=True)[1]
        masks=[np.ones(len(w),bool)]+[groups%4!=i for i in range(4)]
        for i,mask in enumerate(masks):
            if not mask.any():continue
            avg=np.average(y[mask]-base[mask,None,:],axis=0,weights=w[mask])
            mats.append(np.r_[avg[:,1],0.]);rhs.append(.015)
            mats.append(np.r_[-avg[:,2],0.]);rhs.append(.0015)
            mats.append(np.r_[avg[:,0],1.]);rhs.append(0.)
            if i==0:energies.append(-avg[:,0])
    objective=np.r_[-.01*np.mean(energies,axis=0),-1.]
    lp=linprog(objective,A_ub=mats,b_ub=rhs,A_eq=[np.r_[np.ones(len(rules)),0.]],b_eq=[1.],
               bounds=[(0,1)]*len(rules)+[(0,None)],method="highs")
    if not lp.success:raise RuntimeError(lp.message)
    return {r:float(ww) for r,ww in zip(rules,lp.x[:-1]) if ww>1e-9}

def summarize(a,b,weeks,w):
    labs,idx=np.unique(weeks,return_inverse=True);count=len(labs)
    cols=np.stack([b[:,0]-a[:,0],a[:,1]-b[:,1],100*(a[:,2]-b[:,2]),a[:,3]-b[:,3]],axis=1)
    vals=np.zeros((count,4));sw=np.zeros(count);np.add.at(vals,idx,cols*w[:,None]);np.add.at(sw,idx,w)
    sel=np.random.default_rng(8206).multinomial(count,np.full(count,1/count),size=5000)
    boot=sel@vals/(sel@sw)[:,None];means=vals.sum(0)/sw.sum()
    return np.stack([means,*np.quantile(boot,[.025,.975],axis=0)],axis=1).flatten().tolist()

def run():
    a=pd.read_csv(k.DATA/"site_days.csv.gz");b=pd.read_csv(k.DATA/"acn_cal_days.csv.gz")
    data=make_data(pd.concat([a,b],ignore_index=True))
    rules=sorted(set(a.rule)&set(b.rule));sites=["NREL","caltech","jpl"]
    local={s:site_fit(s,data,rules) for s in sites}
    locked=json.loads((k.DATA/"revision/lock.json").read_text());best=locked["chosen"]["primary"]
    raw=locked["actions"][best]
    projection={}
    for name,w in raw.items():
        assert "|" in name
        rule=name.split("|")[1];projection[rule]=projection.get(rule,0)+w
    configs={s:{"robust_projection":projection,"NREL_calibrated":local["NREL"],"locally_calibrated":local[s]} for s in sites}
    (k.DATA/"site_lock.json").write_text(json.dumps({"local_2020":local,"robust_projection":projection,
              "basis":"calendar weeks in calibration only; ACN optimistic timely reporting; simulated repair unavailable"},indent=2))
    records=[];human=[]
    for key,(day,weeks,w,options) in data.items():
        site,split,target,lag,info=key
        if split!="test":continue
        for tag,weights in configs[site].items():
            options[tag]=sum(ww*options[r] for r,ww in weights.items())
        if info=="reported":
            for name,v in options.items():
                if name=="projected_mix":continue
                for ref in ["n4","n6","h6q6"]:
                    if name==ref:continue
                    records.append([site,target,lag,name,ref,len(day),int(w.sum()),len(set(weeks)),
                           *summarize(v,options[ref],weeks,w),float(v[:,4].max())])
    for (site,split,target,lag,info),(days,weeks,w,options) in data.items():
        if site!="NREL" or split!="test" or info!="reported":continue
        for mode,ref in [("human_delayed_update","human_delayed_frozen"),("report_delayed_update","report_delayed_frozen"),
                         ("human_delayed_update","report_delayed_update"),("human_ontime","reported")]:
            a1=data[site,split,target,lag,mode][3];b1=data[site,split,target,lag,ref][3]
            for r in ["n4","h6q6","robust_projection","locally_calibrated"]:
                human.append([target,lag,r,mode,ref,len(days),w.sum(),*summarize(a1[r],b1[r],weeks,w)])
    delta="gain lo hi extra_cost cost_lo cost_hi service_pp service_lo service_hi peak_add peak_lo peak_hi".split()
    pd.DataFrame(records,columns=["site","target","lag","method","reference","days","sessions","weeks",*delta,"violations"]).to_csv(k.DATA/"site_results.csv",index=False)
    pd.DataFrame(human,columns=["target","lag","schedule","forecast","reference","days","sessions",*delta]).to_csv(k.DATA/"human_dispatch.csv",index=False)

if __name__=="__main__":run()
