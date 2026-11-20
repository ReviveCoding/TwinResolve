"""Fixed actual arrival/disconnect windows, hypothetical common site constraints. No real intervention."""
import os,sys,ctypes
import numpy as np,pandas as pd
from people_data import ROOT,nrel,hashnum
import simulate
import continuity
from setup_kernel import OLD
from observations import ratio_ci
def run(cal):
    simulate.init(cal);ordinary=simulate.lib;continuity.init(cal);tariff_kernel=simulate.lib;simulate.lib=ordinary;a=nrel();a=a[a.energy_charged.notna()&(a.energy_charged>0)].copy();a['date']=a.start_date_time.dt.date.astype(str)
    rows=[];others=[];names=['reported_only','uniform_H','paired_q80','ind_q80','individual_history','urgent_schedule','locked_tariff_stage4','locked_tariff_stage5','clairvoyant']
    for day,g in a[a.cut=='test'].groupby('date'):
        g=g.sort_values(['start_date_time','station']).copy()
        if len(g)>8:g=g.iloc[np.sort(np.random.default_rng(hashnum('NREL-day|'+day)).choice(len(g),8,replace=False))].copy()
        if len(g)<2:continue
        # Fix all historical inputs before anyone in the test fleet arrives.
        past=a[a.end_date_time<g.start_date_time.min()].sort_values('end_date_time').tail(128)
        prior=past.tail(56);pick=np.random.default_rng(hashnum('NREL-support|'+day)).permutation(len(prior))[:6];ps=prior.iloc[pick];logs=np.log(ps.dwell/ps.reported)
        # Requested amount is stated in advance. All dispatch controls use this as forecast for both demand scenarios.
        ld=np.log(np.maximum(.1,ps.energy_charged)/ps.kwh_requested).clip(-1.2,.8).to_numpy();lt=logs.to_numpy()
        uht=.517*(.55*np.median(lt)+.45*np.quantile(lt,.2));uhd=.517*(.55*np.median(ld)+.45*np.quantile(ld,.8))
        m=np.median(ld);pht=.517*(m-np.quantile(ld-lt,.8));iht=.517*(m-np.quantile((ld[:,None]-lt[None,:]).ravel(),.8));m*=.517
        day0=pd.Timestamp(day);arr=np.floor((g.start_date_time-day0).dt.total_seconds()/300).astype(int).to_numpy()
        dep=np.maximum(arr+1,np.ceil((g.end_date_time-day0).dt.total_seconds()/300).astype(int).to_numpy())
        forecast=g.reported.to_numpy()/5;demand=g.kwh_requested.to_numpy();phase=np.array([hashnum('phase|'+str(v))%3 for v in g.station])
        personal=[]
        for uid in g.driverId:
            prev=a[(a.driverId==uid)&(a.end_date_time<g.start_date_time.min())].nlargest(12,'end_date_time')
            personal.append(float(np.median(np.log(prev.dwell/prev.reported))) if len(prev)>=3 else uht)
        for scenario,target in [('reported',demand),('historically_delivered',g.energy_charged.to_numpy())]:
            for lag in [0,2]:
                raw=np.column_stack([arr,dep,forecast,target,demand,np.full(len(g),32),np.full(len(g),28),np.full(len(g),.80),np.full(len(g),lag),np.full(len(g),.4),phase])
                for method in names:
                    data=raw.copy();ht,hd,gate,old=(0.,0.,0,0.)
                    if method=='uniform_H':ht,hd=uht,uhd
                    if method=='paired_q80':ht,hd,gate,old=pht,m,1,uht
                    if method=='ind_q80':ht,hd,gate,old=iht,m,1,uht
                    if method=='individual_history':data[:,2]*=np.exp(np.clip(personal,-.7,.6));hd=uhd
                    if method=='urgent_schedule':ht,hd,gate,old=uht+np.log(.72),uhd,1,uht
                    if method=='clairvoyant':data[:,2]=dep-arr;data[:,4]=target
                    pars=np.array([[ht,hd,0,0,0,gate,0,0,old,uhd,0]])
                    if method.startswith('locked_tariff'):
                        # Apply the scheduling rule to the common measured-history estimator. NREL does
                        # not supply the archived per-case physical-query evidence of the simulator.
                        prof=[.55,1.10,1.30] if method=='locked_tariff_stage4' else [.40,.94,1.35]
                        pars=np.array([[uht,uhd,0,0,0,1,0,0,uht,uhd,0,*prof,0]])
                        simulate.lib=tariff_kernel
                    else:simulate.lib=ordinary
                    out=simulate.score(data,pars,g.start_date_time.iloc[0].weekday())[0];assert out[4]==0
                    rows.append([day,g.group.iloc[0],len(g),scenario,lag,method,*out[:6]])
    res=pd.DataFrame(rows,columns='day week n target lag method unmet cost met peak violation solves'.split());res.to_csv(ROOT/'results/field_replay_days.csv',index=False)
    for (target,lag),gg in res.groupby(['target','lag']):
        baseline=gg[gg.method=='uniform_H'].set_index('day')
        for method,h in gg.groupby('method'):
            h=h.set_index('day').reindex(baseline.index)
            # Session-weighted paired contrast and week-block intervals.
            n=h.n.to_numpy();G=np.repeat(h.week.to_numpy(),n);ux=np.repeat((baseline.unmet-h.unmet).to_numpy(),n);cx=np.repeat((h.cost-baseline.cost).to_numpy(),n)
            others.append([target,lag,method,len(h),n.sum(),np.average(h.unmet,weights=n),*ratio_ci(ux,G),*ratio_ci(cx,G),h.violation.max()])
    pd.DataFrame(others,columns='target lag method days sessions unmet gain lo hi cost_add cost_lo cost_hi violations'.split()).to_csv(ROOT/'results/field_replay.csv',index=False)
if __name__=='__main__':run(sys.argv[1])
