"""Measure within-trace time from an observed pilot step to a sustained same-direction current response."""
import json
import numpy as np
import pandas as pd
import kernel as k

def run():
    root=k.OLD/"inputs"
    index=pd.read_json(root/"trace_sampling.json");rows=[];inventory=[]
    for z in index.itertuples():
        path=root/"traces"/(z.digest+".gz")
        if not path.exists():
            inventory.append([z.site,z.period,z.digest,False,0,0,0,0]);continue
        d=pd.read_csv(path)
        d=d.assign(ts=pd.to_datetime(d.iloc[:,0],utc=True,format="mixed",errors="coerce")).dropna(subset=["ts"]).sort_values("ts").drop_duplicates("ts",keep="last")
        t=(d.ts-d.ts.min()).dt.total_seconds().to_numpy();pilot=d["Actual Pilot (A)"].to_numpy(float);current=d["Charging Current (A)"].to_numpy(float)
        valid=np.isfinite(pilot)&np.isfinite(current)&(pilot>=0)&(pilot<=100)&(current>=0)&(current<=100)
        t,p,c=t[valid],pilot[valid],current[valid];eligible=0
        for i in np.where((np.abs(np.diff(p))>=4)&(np.diff(t)>0)&(np.diff(t)<=15))[0]+1:
            left=np.searchsorted(t,t[i]-24);end=np.searchsorted(t,t[i]+60,side="right")
            if i-left<3 or t[i]-t[left]<12 or np.ptp(p[left:i])>1 or np.ptp(c[left:i])>2.0:continue
            pp=p[i:end];cc=c[i:end];tt=t[i:end]
            # Retain incomplete observations when a new command or sample gap ends follow-up.
            breaks=np.where((np.abs(pp-p[i])>1)|np.r_[False,np.diff(tt)>15])[0]
            stop=int(breaks[0]) if len(breaks) else len(tt)
            if stop<3 or tt[stop-1]-tt[0]<12:continue
            pp,cc,tt=pp[:stop],cc[:stop],tt[:stop]
            jump=p[i]-p[i-1];direction=np.sign(jump);base=np.median(c[left:i]);required=max(1.,min(4.,abs(jump)*.25))
            moved=direction*(cc-base)>=required
            sustained=np.flatnonzero(moved[1:]&moved[:-1])
            detected=bool(len(sustained));sec=float(tt[sustained[0]]-tt[0]) if detected else np.nan
            rows.append([z.site,z.period,z.week,z.digest,i,"up" if jump>0 else "down",abs(jump),base,float(p[i]),tt[-1]-tt[0],detected,sec,t[i]-t[i-1]])
            eligible+=1
        inventory.append([z.site,z.period,z.digest,True,len(d),len(t),int(np.sum(np.abs(np.diff(p))>=4)),eligible])
    inv=pd.DataFrame(inventory,columns="site period trace present raw_rows paired_rows raw_steps eligible".split())
    ev=pd.DataFrame(rows,columns="site period week trace sequence direction step_amp prior_amp pilot observed_seconds detected response_sec sample_gap".split())
    inv.to_csv(k.DATA/"trace_coverage.csv",index=False);ev.to_csv(k.DATA/"pilot_events.csv",index=False)
    agg=[]
    for (s,p),v in ev.groupby(["site","period"]):
        yes=v[v.detected]
        agg.append([s,p,len(v),v.trace.nunique(),len(yes),v.detected.mean(),yes.response_sec.median(),
                    yes.response_sec.quantile(.90),v.sample_gap.median(),v.observed_seconds.median()])
    pd.DataFrame(agg,columns="site period events sessions detected fraction median_s p90_s sample_gap_s observation_s".split()).to_csv(k.DATA/"pilot_summary.csv",index=False)
    train=ev[ev.period.astype(str).str.startswith("2019")];test=ev[~ev.period.astype(str).str.startswith("2019")]
    result=[]
    for site,z in test[test.detected].groupby("site"):
        tr=train[(train.site=="caltech")&train.detected];overall=tr.response_sec.median()
        by=tr.groupby("direction").response_sec.median()
        for mode,est in [("instant",np.zeros(len(z))),("training_median",np.full(len(z),overall)),("direction_median",z.direction.map(by).fillna(overall).to_numpy())]:
            e=np.abs(z.response_sec.to_numpy()-est)
            diff=z.response_sec.to_numpy()-e
            groups=pd.DataFrame({"g":z.trace.to_numpy(),"d":diff}).groupby("g").d.agg(["sum","size"])
            ix=np.random.default_rng(611).integers(len(groups),size=(4000,len(groups)))
            boot=groups["sum"].to_numpy()[ix].sum(1)/groups["size"].to_numpy()[ix].sum(1)
            result.append([site,mode,len(z),len(groups),e.mean(),diff.mean(),*np.quantile(boot,[.025,.975])])
    pd.DataFrame(result,columns="site model events traces mae_s gain_vs_zero lo hi".split()).to_csv(k.DATA/"lag_transfer.csv",index=False)
    if train.empty:raise RuntimeError("No source events for field replay")
    print("source events",len(train),"retrospective events",len(test),"detected",int(ev.detected.sum()),flush=True)

if __name__=="__main__":
    run()
