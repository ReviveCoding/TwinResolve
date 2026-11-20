"""Paired outputs and diagnostic contrasts for the registered controller, site and component arms."""
from pathlib import Path
import numpy as np,pandas as pd,json
import ledger
O,P=ledger.O,ledger.P
def arr(row):
 if row.arm=='select38':return ledger.panels(row.cell_id)
 name=row.source;return np.load(O/name)['panels'] if name.startswith('panel/') else None
def run():
 d=ledger.assemble();rows=[];crows=[];qe=[];ar=[]
 def comp(out,fam,reg,ref,cand,a,b):
    assert len(a)==len(b)
    fields={};n=len(a);delta=np.c_[a[:,0]-b[:,0],b[:,1]-a[:,1],b[:,2]-a[:,2],b[:,6]-a[:,6],b[:,7]-a[:,7]]
    rng=np.random.default_rng([284315,n]);chunks=[]
    for _ in range(50):
        draw=rng.integers(0,n,size=(40,n));chunks.append(delta[draw].mean(axis=1))
    ci=np.quantile(np.concatenate(chunks),[.025,.975],axis=0);means=delta.mean(axis=0)
    for i,k in enumerate(['gain_kWh','extra_USD','service_change','harm_fraction_change','tail_harm_change']):fields.update({k:means[i],k+'_lo':ci[0,i],k+'_hi':ci[1,i]})
    out.append(dict(family=fam,condition=reg,reference=ref,candidate=cand,n=n,**fields))
 entries={row.cell_id:row for row in d.itertuples()}
 for r in d.itertuples():
    a=arr(r)
    if a is None:continue
    rows.append(dict(cell_id=r.cell_id,family=r.family,condition=r.condition,arm=r.arm,panels=len(a),mean_unmet=a[:,0].mean(),mean_cost=a[:,1].mean(),service=a[:,2].mean(),mean_daily_peak_kW=a[:,3].mean(),issued_violations_max_per_panel=a[:,4].max(),mean_replans_or_solves=a[:,5].mean(),harm_vs_H_over_point1=a[:,6].mean(),mean_within_panel_CVaR10_vs_H=a[:,7].mean(),mean_checks_per_day=a[:,8].mean(),mean_transfers_per_day=a[:,9].mean(),per_check_rate=a[:,9].sum()/max(1,a[:,8].sum()),implementation=r.source))
    ref=None
    if r.family=='C':ref='B.'+r.condition+'.H0735'
    if r.family=='S' and r.arm=='FULL':ref='S.'+r.condition+'.frozen4'
    if r.family=='G' and r.arm in ('graph','shuffle','noPhase','noFeeder','tcnSet'):ref='G.'+r.condition+'.set'
    if r.family=='G' and r.arm in ('lstmExact','resetDebt','independentRepair','finiteDiff'):ref='G.'+r.condition+'.statExact'
    if r.family=='Q' and r.arm!='none':ref='Q.'+r.condition+'.none'
    if ref is not None and ref in entries and arr(entries[ref]) is not None:comp(crows,r.family,r.condition,ref,r.cell_id,arr(entries[ref]),a)
 for reg in ('normal','stress'):
    for k in (2,4):
        q='Q.'+reg+'.';a=arr(entries[q+'fixedType_'+str(k)]);b=arr(entries[q+'joint_'+str(k)])
        if a is not None and b is not None:comp(crows,'Q',reg,q+'fixedType_'+str(k),q+'joint_'+str(k),a,b)
    for ref,can in [('H0735','frozen4'),('frozen4','P0T'),('costmix','P0T'),('H0735','P0T')]:
        p='B.'+reg+'.';comp(crows,'B',reg,p+ref,p+can,arr(entries[p+ref]),arr(entries[p+can]))
    tar='A.'+reg+'.pht_pairedABC_4';x=arr(entries[tar])
    for v in ('directRate','directHarm'):
        r='A.'+reg+'.'+v;y=arr(entries[r])
        rate_x=x[:,9].sum()/max(1,x[:,8].sum());rate_y=y[:,9].sum()/max(1,y[:,8].sum())
        ar.append([reg,v,rate_x,rate_y,rate_y-rate_x,x[:,6].mean(),y[:,6].mean(),y[:,6].mean()-x[:,6].mean()])
 PD=pd.DataFrame(rows);PD.to_csv(O/'operating_metrics.csv',index=False);c=pd.DataFrame(crows);c.to_csv(O/'component_contrasts.csv',index=False)
 pd.DataFrame(ar,columns='regime control ABC_action_per_check control_action_per_check action_diff ABC_session_harm_vs_H control_session_harm_vs_H harm_rate_diff'.split()).to_csv(O/'match_audit.csv',index=False)
 query_costs()
 site_summary()
def query_costs():
 c=pd.read_csv(O/'component_contrasts.csv');qe=[]
 for r in (0,1):
    reg=('normal','stress')[r];q=pd.read_csv(O/f'lookup_budget_{r}.csv');s='Q.'+reg+'.'
    for row in q.itertuples():
        arm=row.arm.split('Qv2_')[1]
        if arm=='none':continue
        a=c[(c.reference==s+'none')&(c.candidate==s+arm)].iloc[0];queries_per_session=row.requested/(64*row.panels);both_realized=row.requested/(128*row.panels)
        qe.append(dict(regime=reg,arm=arm,queries_per_session=queries_per_session,gain_kWh_per_session=a.gain_kWh,break_even_kWh_equivalent_per_query=a.gain_kWh/queries_per_session if queries_per_session else 0,queries_per_session_reused_two_days=both_realized,break_even_if_reused_two_real_days=a.gain_kWh/both_realized if both_realized else 0,lo=a.gain_kWh_lo,hi=a.gain_kWh_hi))
 pd.DataFrame(qe).to_csv(O/'query_break_even.csv',index=False)
def site_summary():
 z=pd.read_csv(O/'site_days.csv.gz');z[['family','env','arm']]=z.id.str.split('.',expand=True);sr=[]
 for (env,t),s in z.groupby(['env','target']):
    base=s[s.arm=='frozen4'].set_index('date')
    for a,b in s.groupby('arm'):
        b=b.set_index('date').loc[base.index];w=b.n.to_numpy();g=(base.unmet-b.unmet).to_numpy();dc=(b.cost-base.cost).to_numpy();week=pd.to_datetime(base.index).to_period('W').astype(str)
        group=pd.DataFrame(dict(week=week,w=w,g=w*g,c=w*dc)).groupby('week').sum();rng=np.random.default_rng(7529);ids=rng.integers(len(group),size=(10000,len(group)));bs=group.g.to_numpy()[ids].sum(1)/group.w.to_numpy()[ids].sum(1)
        sr.append([env,t,a,len(b),len(group),w.sum(),np.average(b.unmet,weights=w),np.average(b.cost,weights=w),np.average(g,weights=w),*np.quantile(bs,[.025,.975]),np.average(dc,weights=w)])
 pd.DataFrame(sr,columns='env target arm dates weeks sessions unmet cost gain_vs_frozen lo_week hi_week cost_vs_frozen'.split()).to_csv(O/'site_paired_summary.csv',index=False)
if __name__=='__main__':run()
