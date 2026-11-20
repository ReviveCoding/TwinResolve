"""Paired panel economics and stress attribution; held-out real charging-current diagnostics."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.stats import norm, wasserstein_distance, ks_2samp, t
from scipy.spatial.distance import jensenshannon

def main(project, dest):
    res=project/'results'; dest.mkdir(exist_ok=True,parents=True)
    def save(name,rows):
        pd.DataFrame(rows).to_csv(dest/(name+'.csv'),index=False)
    def panel(r,env,a):
        return np.load(res/'panel'/f'3_{r}_{env}_{a}.npz')['panels']
    def mean_ci(x):
        n=len(x); mu=x.mean();se=x.std(ddof=1)/np.sqrt(n);return (mu,mu-1.96*se,mu+1.96*se)
    front=[];budget=[];scenario=[];na=[];pa=[]
    op=pd.read_csv(res/'operating_metrics.csv').query("family=='B'")
    for regime,table in op.groupby('condition'):
        r=int(regime=='stress'); names=table.arm.to_list(); vals=table[['mean_unmet','mean_cost']].to_numpy()
        hcost=table.query("arm=='H0735'").mean_cost.iloc[0]
        dominates={}
        for i,(a,(u,c)) in enumerate(zip(names,vals)):
            ds=[names[j] for j,b in enumerate(vals) if np.all(b<=[u,c]) and np.any(b<[u,c])]
            dominates[a]=ds
            front.append(dict(regime=regime,policy=a,unmet=u,cost=c,extra_cost_vs_H=c-hcost,pareto=not ds,dominators=','.join(ds)))
        for cap in [0,.005,.01,.015,.02,.025,.03,.05,.10,.30]:
            good=vals[:,1]<=hcost+cap+1.e-10
            idx=np.where(good)[0][np.argmin(vals[good,0])]
            budget.append(dict(regime=regime,cap_USD_vs_H=cap,winner_at_point_estimates=names[idx],unmet=vals[idx,0],cost=vals[idx,1],feasible=int(good.sum())))
        fl=panel(r,'legacy','FULLintegrated')
        for a in ['H0735','old4h','costmix','frozen4','P0M','P0T','P1T','sLLFgrid','RR']:
            y=panel(r,'legacy',a); gu=y[:,0]-fl[:,0];co=fl[:,1]-y[:,1];ser=100*(fl[:,2]-y[:,2]);pk=fl[:,3]-y[:,3]
            for name,vec in [('gain',gu),('extra_cost',co),('service_gain_pp',ser),('peak_delta_kW',pk)]:
                m,l,h=mean_ci(vec);pa.append(dict(regime=regime,ref=a,metric=name,mean=m,lower95=l,upper95=h,p10=np.quantile(vec,.1),p50=np.median(vec),p90=np.quantile(vec,.9),fraction_positive=(vec>1.e-7).mean(),sd=np.std(vec,ddof=1),n=len(vec)))
            for willingness in [0,.05,.10,.20,.50,1.]:
                v=gu*willingness-co; m,l,h=mean_ci(v)
                na.append(dict(regime=regime,ref=a,value_USD_per_unserved_kWh=willingness,FULL_net_value_USD=m,lower95=l,upper95=h,panel_benefit_fraction=(v>0).mean(),crossover_USD_per_kWh=co.mean()/gu.mean() if abs(gu.mean())>1.e-9 else np.nan))
        for path in sorted((res/'panel').glob(f'3_{r}_*_FULLintegrated.npz')):
            env=path.stem.split('_')[2]; m=np.load(path)['panels']
            for a in ['H0735','frozen4','P0M','P0T']:
                y=panel(r,env,a); u=y[:,0]-m[:,0]; c=m[:,1]-y[:,1]; base=panel(r,'legacy',a)[:,0]-fl[:,0]; change=u-base
                mu,lo,hi=mean_ci(u);mc,cl,ch=mean_ci(c);md,dl,dh=mean_ci(change)
                scenario.append(dict(regime=regime,perturbation=env,ref=a,panels=len(u),gain=mu,gain_lo=lo,gain_hi=hi,extra_cost=mc,cost_lo=cl,cost_hi=ch,diff_from_unperturbed_gain=md,diff_lo=dl,diff_hi=dh,service_gain_pp=100*(m[:,2]-y[:,2]).mean(),peak_delta_kW=(m[:,3]-y[:,3]).mean()))
    save('policy_pareto',front);save('budget_frontier',budget);save('net_value',na);save('panel_distribution',pa);save('stress_sensitivity',scenario)
    native=pd.read_csv(res/'native_independent_paired_days.csv');public=[]
    for env,gr in native.groupby('env'):
        f=gr[gr.arm.eq('FULLintegrated')].set_index(['panel','case','future_day'])
        for a,g in gr.groupby('arm'):
            if a=='FULLintegrated':continue
            g=g.set_index(['panel','case','future_day']).reindex(f.index); assert g.unmet.notna().all() and f.index.get_level_values('panel').is_unique
            delta=g.unmet-f.unmet
            public.append(dict(regime=env,ref=a,n_days=len(g),mean_gain=delta.mean(),median_gain=delta.median(),P10=delta.quantile(.1),P90=delta.quantile(.9),day_win_rate=(delta>1.e-6).mean(),day_loss_rate=(delta< -1.e-6).mean(),cost_diff=(f.cost-g.cost).mean()))
    save('public_code_paired_days',public)
    # Site-port performance uses the same date and target denominator for each method.
    site=pd.read_csv(res/'site_days.csv.gz'); site[['tag','env','arm']]=site.id.str.split('.',expand=True);site.date=pd.to_datetime(site.date); site['is_weekend']=site.date.dt.dayofweek>=5
    site_out=[]
    for (env,target),d in site.groupby(['env','target']):
        h=d[d.arm=='FULLsite'].set_index('date')
        for arm in ['frozen4','P0M','ASAQC']:
            a=d[d.arm==arm].set_index('date').loc[h.index];assert (h.n==a.n).all()
            for name,m in [('all',np.ones(len(a),bool)),('weekday',~h.is_weekend),('weekend',h.is_weekend)]:
                if not np.any(m):continue
                dif=(a.unmet-h.unmet)[m];w=h.n[m]; avg=np.average(dif,weights=w)
                site_out.append(dict(site_env=env,target=target,ref=arm,slice=name,dates=int(m.sum()),sessions=int(w.sum()),gain=avg,cost_diff=np.average((h.cost-a.cost)[m],weights=w),day_win_rate=(dif>1.e-6).mean()))
    save('site_replay',site_out)
    # Event features are measured before or at the pilot change. Targets are never used as features.
    obs=np.load(project/'data/field_fresh.npz'); pred=np.load(project/'data/field_predictions.npz')
    Y=obs['y'];A=obs['static'];n=len(Y);preds={str(k):v[:n] for k,v in zip(pred['names'],pred['pred'])}
    seeds=np.random.default_rng(8675309); field=[];reswe=[];shifts=[];checks=[];funnel=[]
    roles=obs['role']; identities=obs['trace']; weeks=obs['week']; train=roles=='train'; site_masks={'Caltech':roles=='test','Office1':obs['site']=='office_01','JPL':obs['site']=='jpl'}
    named={'Caltech':'futureWeeks','Office1':'unseenSite','JPL':'transferJPL'}
    published=pd.read_csv(res/'field.csv').set_index('id')
    def errpan(site,mask):
        ids,idx=np.unique(identities[mask],return_inverse=True); first=np.unique(idx,return_index=True)[1]; ww,wi=np.unique(weeks[mask][first],return_inverse=True)
        assert all(len(np.unique(weeks[mask][idx==s]))==1 for s in range(len(ids)))
        return ids,idx,ww,wi
    def bmeans(vec,index):
        return np.bincount(index,weights=vec)/np.bincount(index)
    for s,sm in site_masks.items():
        for (name,sub) in [('all',np.ones(n,bool)),('rising',A[:,2]>0),('falling',A[:,2]<0),('prior_current_near_pilot',abs(A[:,3]-A[:,0])<1),('prior_current_below_pilot_by_4A',A[:,3]<=A[:,0]-4),('step_lt8A',abs(A[:,2])<8),('step_ge8A',abs(A[:,2])>=8),('history_lag_ge4s',obs['seq'][:,:,-1].max(1)>=4)]:
            m=sm&sub
            if m.sum()==0:continue
            tr,ix,uw,wi=errpan(s,m); cnt=np.bincount(wi);B=5000
            w=seeds.multinomial(len(uw),np.ones(len(uw))/len(uw),size=B)
            den=w@cnt; ref=bmeans(abs(preds['physical'][m]-Y[m]).mean(1),ix)
            for model in ['physical','tree','treeRes','lstmWall','lstmDualABC','tcn','persist']:
                er=preds[model][m]-Y[m]; ape=abs(er);pes=bmeans(ape.mean(1),ix); v=ref-pes
                boot=(w@np.bincount(wi,weights=v))/den
                field.append(dict(site=s,slice=name,model=model,events=int(m.sum()),sessions=len(tr),weeks=len(uw),session_MAE=pes.mean(),gain_vs_physical_A=v.mean(),gain_lo=np.quantile(boot,.025),gain_hi=np.quantile(boot,.975),session_mean_bias_A=bmeans(er.mean(1),ix).mean(),RMSE_equal_session_A=np.sqrt(bmeans((er**2).mean(1),ix).mean()),session_MAE_p90=np.quantile(pes,.9),session_MAE_p95=np.quantile(pes,.95),MAE4_equal_session=bmeans(ape[:,0],ix).mean(),MAE12_equal_session=bmeans(ape[:,1],ix).mean(),MAE24_equal_session=bmeans(ape[:,2],ix).mean(),win_session_fraction=(v>1.e-6).mean()))
                if name=='all':
                    old=published.at['F.'+named[s]+'.'+model,'mae_A']; assert abs(old-pes.mean())<1.e-6
                    for ww in np.unique(wi):
                        u=wi==ww
                        rec=dict(site=s,model=model,week=uw[ww],sessions=int(u.sum()),gain= v[u].mean(),mean_MAE=pes[u].mean(),leave_one_week_out_gain=v[~u].mean() if (~u).any() else np.nan)
                        reswe.append(rec)
            for a,b in [('tree','treeRes'),('lstmWall','lstmDualABC'),('lstmDualABC','treeRes')]:
                v=bmeans(abs(preds[a][m]-Y[m]).mean(1)-abs(preds[b][m]-Y[m]).mean(1),ix)
                boot=w@np.bincount(wi,weights=v)/den
                checks.append(dict(site=s,slice=name,ref=a,candidate=b,n_sessions=len(v),weeks=len(uw),gain_A=v.mean(),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),session_win=(v>1.e-6).mean()))
        for idx,label in [(0,'last_pilot_A'),(1,'new_pilot_A'),(2,'step_A'),(3,'last_current_A'),(5,'time_since_connection_hr'),(8,'previous_stable_min')]:
            x=A[train,idx];u=A[sm,idx];cuts=np.unique(np.quantile(x,np.linspace(0,1,11))[1:-1]);edges=np.r_[-np.inf,cuts,np.inf];p=np.histogram(x,edges)[0]/len(x);q=np.histogram(u,edges)[0]/len(u)
            shifts.append(dict(site=s,feature=label,train_events=len(x),test_events=len(u),train_median=np.median(x),test_median=np.median(u),wasserstein=wasserstein_distance(x,u),KS_distance=ks_2samp(x,u).statistic,jensen_shannon_distance=jensenshannon(p,q,base=2),fraction_outside_train_minmax=((u<x.min())|(u>x.max())).mean()))
    audit=pd.read_csv(res/'trace_audit.csv')
    for site,d in audit.groupby('site'):
        for status,g in d.groupby('status'):
            funnel.append(dict(site=site,status=status,source_traces=len(g),traces_with_eligible_events=(g.events>0).sum(),events=int(g.events.sum())))
    save('field_error_slices',field);save('field_head_to_head',checks);save('field_week_stability',reswe);save('field_feature_shift',shifts);save('field_data_funnel',funnel)
    cov=pd.read_csv(res/'field_coverage_bridge.csv').copy();cov['gap_vs_90_pct_points']=100*(cov.coverage90-.90);save('field_calibration',cov)
    # Report the published interval/latency/simulation facts alongside new calculations.
    for filename in ['historical_release_guards','compiled_decision_latency','field_block_sensitivity','native_independent_contrasts','exploratory_results','mechanism_contrasts','query_break_even','site_support']:
        df=pd.read_csv(res/(filename+'.csv'));save('source_'+filename,df)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.project,a.out)
