import json
import numpy as np
import pandas as pd
import kernel as k
from people_data import nrel,hashnum
import site_replay as site
import site_analysis as ana
from scipy.optimize import linprog

DIR=k.DATA/"site_revision"
NAMES=["n4","reported_only","short","long","lower","higher","short_lower","short_higher",
       "urgent_time","urgent_both","balance_demand","balance_reverse","balance_time","feasible_energy","feasible_time",
       "cheap_only","cheap_no_postpone","urgent_peak","long_cheap","lowrate_long","midrate_priority"]

def predictions(key,rd,rq,arrival,theta):
    dur=rd.copy();req=rq.copy();ht,hd=theta
    ratio=rq/(np.maximum(rd,1)*32*208/12000.)
    hi=ratio>.75;low=ratio<.45;middle=(ratio>=.45)&(ratio<=.9)
    hour=(arrival%288)/12
    if key=="reported_only":ht=hd=0.
    if key in ["short","short_lower","short_higher"]:dur*=.83
    if key=="long":dur*=1.18
    if key in ["lower","short_lower"]:req*=.90
    if key in ["higher","short_higher"]:req*=1.10
    if key in ["urgent_time","urgent_both"]:dur[hi]*=.75
    if key=="urgent_both":req[hi]*=1.07
    if key=="balance_demand":req[hi]*=1.10;req[low]*=.90
    if key=="balance_reverse":req[hi]*=.90;req[low]*=1.10
    if key=="balance_time":dur[hi]*=.78;dur[low]*=1.13
    if key=="feasible_energy":req[ratio>.95]*=.86;req[middle]*=1.12
    if key=="feasible_time":dur[middle]*=.75;dur[ratio>.95]*=1.08
    if key=="long_cheap":dur[(rd>48)&(hour<15)]*=.78
    if key=="lowrate_long":dur[low]*=.79
    if key=="midrate_priority":req[middle]*=1.08;dur[middle]*=.85
    pars=k.spec([ht,hd,0.,0.,0.],"n4")
    priced={"cheap_only":[.7,1.,1.],"cheap_no_postpone":[.75,.94,.92],"urgent_peak":[1.,1.,.8]}
    if key in priced:
        pars[5]=1.;pars[11:14]=priced[key]
    return dur,req,np.array([pars])

def days(site_name,a,split):
    a=a[a.energy_charged.notna()&(a.energy_charged>0)].copy();a["date"]=a.start_date_time.dt.date.astype(str);rows=[]
    source=site.lag_table()
    for day,g in a[a.cut==split].groupby("date"):
        g=g.sort_values(["start_date_time","station"])
        if len(g)>8:g=g.iloc[np.sort(np.random.default_rng(hashnum("NREL-day|"+day)).choice(len(g),8,replace=False))]
        if len(g)<2:continue
        prev=a[a.end_date_time<g.start_date_time.min()].sort_values("end_date_time").tail(56)
        if len(prev)<6:continue
        v=prev.iloc[np.random.default_rng(hashnum("NREL-support|"+day)).permutation(len(prev))[:6]]
        lt=np.log(v.dwell/v.reported);le=np.log(np.maximum(.1,v.energy_charged)/v.kwh_requested).clip(-1.2,.8)
        ht=.517*(.55*np.median(lt)+.45*np.quantile(lt,.2));hd=.517*(.55*np.median(le)+.45*np.quantile(le,.8))
        midnight=pd.Timestamp(day);n=len(g);rq=g.kwh_requested.to_numpy();rd=g.reported.to_numpy()/5
        ar=np.floor((g.start_date_time-midnight).dt.total_seconds()/300).to_numpy()
        dep=np.maximum(ar+1,np.ceil((g.end_date_time-midnight).dt.total_seconds()/300).to_numpy())
        phase=np.array([hashnum("phase|"+str(s))%3 for s in g.station])
        for lag,lags in site.draw_lags(site_name+day,g.station,source).items():
            if lag=="sampled_slow":continue
            for target,need in [("requested",rq),("delivered",g.energy_charged.to_numpy())]:
                for key in NAMES:
                    dur,req,pars=predictions(key,rd,rq,ar,[ht,hd])
                    xs=np.column_stack([ar,dep,dur,need,req,np.full(n,32),np.full(n,28),np.full(n,.8),lags,np.full(n,.4),phase])
                    o=k.score(xs,pars,midnight.weekday(),4)[0];assert o[4]==0
                    cmd=o[8+n:]
                    if key=="n4":baseline_cmd=cmd
                    rows.append([site_name,split,day,g.group.iloc[0],n,target,lag,"reported",key,*o[:5],(baseline_cmd!=cmd).mean()])
    return rows

def run():
    DIR.mkdir(exist_ok=True);k.init()
    ac=site.acn_sessions();ac.loc[ac.period_tag.str.startswith("2020"),"cut"]="cal"
    sources=[("NREL",nrel())]+list(ac.groupby("site"));sites=[s for s,g in sources]
    cols="site split day week n target lag information rule unmet cost service peak violations first_changed_n4".split()
    def collect(split):
        all_days=[]
        for site_name,a in sources:
            all_days.extend(days(site_name,a,split))
        v=pd.DataFrame(all_days,columns=cols);v.to_csv(DIR/f"{split}_days.csv.gz",index=False);return ana.make_data(v)
    cal=collect("cal");locks={};fixed={}
    for s in sites:
        locks[s]=ana.site_fit(s,cal,NAMES)
        stats=[]
        for name in NAMES:
            energy=[];cost=[];service=[]
            for (st,_,_,_,_),(d,w,n,rules) in cal.items():
                if st!=s:continue
                labs,wi=np.unique(w,return_inverse=True)
                for mask in [np.ones(len(w),bool)]+[wi%4!=i for i in range(4)]:
                    v=np.average(rules[name][mask]-rules["n4"][mask],axis=0,weights=n[mask])
                    energy.append(-v[0]);cost.append(v[1]);service.append(v[2])
            if max(cost)<=.015+1e-10 and min(service)>=-.0015-1e-10:stats.append((min(energy),np.mean(energy),name))
        fixed[s]=max(stats)[2]
    (DIR/"lock.json").write_text(json.dumps({"local":locks,"fixed":fixed},indent=2))
    test=collect("test");rows=[];custom=[]
    for (s,_,target,lag,_),(days_,weeks,n,ops) in test.items():
        for name,mix in [("local",locks[s]),("transport_NREL",locks["NREL"])]:
            ops[name]=sum(w*ops[key] for key,w in mix.items())
        for name in [*NAMES,"local","transport_NREL"]:
            for ref in dict.fromkeys(["n4",fixed[s]]) if name in ["local","transport_NREL"] else ["n4"]:
                if name==ref:continue
                rows.append([s,target,lag,name,ref,len(days_),int(n.sum()),len(set(weeks)),*ana.summarize(ops[name],ops[ref],weeks,n),ops[name][:,4].max()])
    pd.DataFrame(rows,columns="site target lag method reference days sessions weeks gain lo hi extra_cost cost_lo cost_hi service_pp service_lo service_hi peak_add peak_lo peak_hi violations".split()).to_csv(DIR/"effects.csv",index=False)
    print(locks,flush=True)

if __name__=="__main__":run()
