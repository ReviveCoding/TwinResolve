"""Evaluate schedule and as-of human forecast updates on historical workplace sessions."""
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import field_dynamics as fd
import kernel as k
from people_data import hashnum,nrel

def acn_sessions():
    paths=sorted(Path(os.environ.get("ACN_SESSIONS",k.ROOT.parent/"twin_experiment/data/session")).glob("*.csv.gz"))
    frames=[]
    for path in paths:
        site,period=path.name.split("_")[:2];d=pd.read_csv(path)
        d=d[d.claimed.eq(True)].copy()
        for col in ["arrival","departure","estimated_departure"]:
            d[col]=pd.to_datetime(d[col],utc=True,errors="coerce",format="mixed")
        d["dwell"]=(d.departure-d.arrival).dt.total_seconds()/60
        d["reported"]=(d.estimated_departure-d.arrival).dt.total_seconds()/60
        d["start_date_time"]=d.arrival.dt.tz_convert("America/Los_Angeles").dt.tz_localize(None)
        d["end_date_time"]=d.departure.dt.tz_convert("America/Los_Angeles").dt.tz_localize(None)
        d["energy_charged"]=d["delivered_energy (kWh)"];d["kwh_requested"]=d["requested_energy (kWh)"]
        d["station"]=d.station_id;d["site"]=site;d["period_tag"]=period;d["cut"]="test" if period.startswith("2021") else "history"
        d=d[d.dwell.between(1,1440)&d.reported.between(1,1440)&d.kwh_requested.between(.1,150)&(d.energy_charged>0)]
        frames.append(d)
    a=pd.concat(frames,ignore_index=True).drop_duplicates(["site","session_id"])
    a["group"]=a.start_date_time.dt.to_period("W").astype(str)
    return a

def lag_table():
    ev=pd.read_csv(k.DATA/"pilot_events.csv")
    v=ev[(ev.site=="caltech")&ev.period.str.startswith("2019")]
    return [g.reset_index(drop=True) for _,g in v.groupby("trace")]

def draw_lags(day,station,source):
    short=[];long=[]
    rng=np.random.default_rng(hashnum("empirical-pilot|"+day))
    for _ in station:
        trace=source[rng.integers(len(source))];r=trace.iloc[rng.integers(len(trace))]
        short.append((r.response_sec if r.detected else r.observed_seconds)/300.)
        long.append((r.response_sec if r.detected else 600.)/300.)
    return {"instant":np.zeros(len(station)),"ten_min":np.full(len(station),2.),"sampled_capped":np.array(short),"sampled_slow":np.array(long)}

def study(site,table,preds,lag_source,rules):
    # Only NREL has a request timestamp. ACN declared fields are an explicitly optimistic availability scenario.
    a=table[table.energy_charged.notna()&(table.energy_charged>0)].copy()
    a["date"]=a.start_date_time.dt.date.astype(str);result=[]
    for (cut,day),gg in a[a.cut.isin(["cal","test"])].groupby(["cut","date"]):
        g=gg.sort_values(["start_date_time","station"])
        if len(g)>8:
            rng=np.random.default_rng(hashnum("NREL-day|"+day));g=g.iloc[np.sort(rng.choice(len(g),8,replace=False))]
        if len(g)<2:continue
        past=a[a.end_date_time<g.start_date_time.min()].sort_values("end_date_time").tail(56)
        if len(past)<6:continue
        ps=past.iloc[np.random.default_rng(hashnum("NREL-support|"+day)).permutation(len(past))[:6]]
        lt=np.log(ps.dwell/ps.reported);le=np.log(np.maximum(.1,ps.energy_charged)/ps.kwh_requested).clip(-1.2,.8)
        ht=.517*(.55*np.median(lt)+.45*np.quantile(lt,.2));hd=.517*(.55*np.median(le)+.45*np.quantile(le,.8))
        theta=[ht,hd,0,0,0];size=len(g);midnight=pd.Timestamp(day)
        start=np.floor((g.start_date_time-midnight).dt.total_seconds()/300).astype(int).to_numpy()
        end=np.maximum(start+1,np.ceil((g.end_date_time-midnight).dt.total_seconds()/300).astype(int).to_numpy())
        phase=np.array([hashnum("phase|"+str(s))%3 for s in g.station]);rd=g.reported.to_numpy()/5;rq=g.kwh_requested.to_numpy()
        profiles={"reported":(rd,rq,None)}
        if preds is not None:
            ix=g.index
            a0,a15,b0=preds["15_0"][ix],preds["15_15"][ix],preds["0_0"][ix]
            upd=np.column_stack([np.full(size,3),a15[:,0]/5,a15[:,1]])
            upd_reports=np.column_stack([np.full(size,3),a15[:,3]/5,a15[:,1]])
            profiles.update({"human_ontime":(b0[:,0]/5,b0[:,1],None),
                "human_delayed_frozen":(a0[:,0]/5,a0[:,1],None),"human_delayed_update":(a0[:,0]/5,a0[:,1],upd),
                "report_delayed_frozen":(a0[:,3]/5,a0[:,1],None),"report_delayed_update":(a0[:,3]/5,a0[:,1],upd_reports)})
        for target,need in [("requested",rq),("delivered",g.energy_charged.to_numpy())]:
            for lag,lags in draw_lags(site+day,g.station,lag_source).items():
                if site!="NREL" and lag=="sampled_slow":continue
                for info,(forecast,wanted,update) in profiles.items():
                    xs=np.column_stack([start,end,forecast,need,wanted,np.full(size,32),np.full(size,28),
                                        np.full(size,.8),lags,np.full(size,.4),phase])
                    commands={}
                    for rule in rules:
                        o=fd.field_score(xs,theta,rule,midnight.weekday(),update);assert o[4]==0
                        cmd=o[8+size:]
                        if rule=="n4":commands["base"]=cmd
                        result.append([site,cut,day,g.group.iloc[0],size,target,lag,info,rule,*o[:5],float((cmd!=commands["base"]).mean())])
                    if info=="human_delayed_update" and target=="requested" and lag=="instant":
                        changed=update.copy();changed[:,1:]*=1.75
                        before_any_update=start<start.min()+3
                        other=fd.field_score(xs,theta,"n4",midnight.weekday(),changed)[8+size:]
                        np.testing.assert_array_equal(other[before_any_update],commands["base"][before_any_update])
    return result

def run():
    fd.init()
    vrng=np.random.default_rng(8821)
    for q in range(15):
        xs=k.simulate.bank.fleet(vrng,1,2,2,2,q%3,False)
        theta=[.1,-.05,.02,.35,0.]
        for rule in ["n4","h4q4","h6q6","h4_price"]:
            original=k.score(xs,np.array([k.spec(theta,rule)]),q%7,k.RULES[rule][0])[0]
            np.testing.assert_allclose(fd.field_score(xs,theta,rule,q%7),original,atol=1e-9,rtol=0)
    lock=json.loads((k.DATA/"policy_lock.json").read_text())
    # A field projection uses the same session forecaster in all arms; simulated repair queries are unavailable.
    weights=lock["training_distribution"];nonzero=[x.split("|")[1] for x,w in weights.items() if w>1e-10]
    rules=list(dict.fromkeys(["n4","n6","h4q4","h6q6","h4q5","h4q6",lock["families"]["v2_schedule"].split("|")[1],
                             lock["families"]["finish"].split("|")[1],lock["families"]["uptake"].split("|")[1],*nonzero]))
    source=lag_table();pred=np.load(k.ROOT/"build/human_predictions.npz")
    tables=[("NREL",nrel(),pred)]+[(s,g,None) for s,g in acn_sessions().groupby("site")]
    all_rows=[]
    for site,a,models in tables:
        r=study(site,a,models,source,rules);all_rows.extend(r);print(site,len(r),flush=True)
    df=pd.DataFrame(all_rows,columns="site split day week n target lag information rule unmet cost service peak violations first_changed_n4".split())
    # Expectation of a randomized day-level mix. All projection coefficients are from synthetic fit cases.
    dist={}
    for s,w in weights.items():dist[s.split("|")[1]]=dist.get(s.split("|")[1],0.)+w
    m=df[df.rule.isin([key for key,w in dist.items() if w>1e-10])].copy()
    metrics=["unmet","cost","service","peak","violations","first_changed_n4"]
    for col in metrics:m[col]*=m.rule.map(dist)
    group=["site","split","day","week","n","target","lag","information"]
    m=m.groupby(group,as_index=False)[metrics].sum();m["rule"]="projected_mix"
    raw=pd.concat([df,m],ignore_index=True)
    old=pd.read_csv(k.BASE/"results/field_replay_days.csv")
    old=old[old.method.isin(["uniform_H","locked_tariff_stage5"])].copy()
    old["rule"]=old.method.map({"uniform_H":"n4","locked_tariff_stage5":"h4q4"})
    old["target"]=old.target.map({"reported":"requested","historically_delivered":"delivered"});old["lag"]=old.lag.map({0:"instant",2:"ten_min"})
    prev=df[(df.site=="NREL")&(df.split=="test")&(df.information=="reported")]
    keys=["day","week","n","rule","target","lag"]
    test=old.merge(prev,on=keys,validate="1:1");assert len(test)==1528
    for c in ["unmet","cost","peak"]:np.testing.assert_allclose(test[c+"_x"],test[c+"_y"],rtol=0,atol=1e-8)
    raw.to_csv(k.DATA/"site_days.csv.gz",index=False)
    print("matched all 1528 original NREL control rows",flush=True)

if __name__=="__main__":run()
