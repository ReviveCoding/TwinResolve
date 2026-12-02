"""Paired operating diagnostics. Launch python analyze.py PROJECT_ROOT [TABLE_DIR]."""
from pathlib import Path
from itertools import combinations
import sys
import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score

def interval(f,x,rng=71429):
    a=np.asarray(x,dtype=float)
    w=pd.DataFrame({'z':a,'k':np.asarray(f)}).groupby('k').z.agg(['sum','count'])
    k=len(w)
    if k<8 or len(a)<30: return np.nan,np.nan
    generator = np.random.default_rng(rng)
    probability = np.full(k, 1 / k)
    sums = w["sum"].to_numpy()
    counts = w["count"].to_numpy()
    ratios = np.empty(5000)
    for start in range(0, len(ratios), 128):
        end = min(start + 128, len(ratios))
        draws = generator.multinomial(k, probability, end - start)
        ratios[start:end] = (draws @ sums) / (draws @ counts)
    return np.quantile(ratios, [.025, .975])


def main(root: Path, out: Path) -> None:
    out.mkdir(parents=True,exist_ok=True)
    S=root/'twin_slicing'; D=root/'twin_dispatch_revision'
    dims=['arrival','demand','dwell','other_connected']
    splits=['confirmation','stress']
    refs=['base','matched_sllf','plain_sllf']
    tables={}
    def add(tab,**row): tables.setdefault(tab,[]).append(row)
    def profile(tag,f):
        for k in ['base','candidate','matched_sllf','plain_sllf']:
            assert np.isfinite(f[k]).all() and f[k].min()>=0
        assert not f[dims+['panel']].isna().any().any()
        add('quality',dataset=tag,rows=len(f),clusters=f.panel.nunique(),null_cells=int(f[dims+refs+['candidate','panel']].isna().sum().sum()),min_shortage=f[refs+['candidate']].min().min(),max_shortage=f[refs+['candidate']].max().max())
    def perf(tag,f,ref):
        a=f[ref].to_numpy(); b=f.candidate.to_numpy();g=a-b
        lo,hi=interval(f.panel,g)
        add('distribution',cohort=tag,ref=ref,n=len(g),base=a.mean(),candidate=b.mean(),mean_gain=g.mean(),ci_low=lo,ci_high=hi,mean_positive_kWh=np.maximum(g,0).mean(),mean_negative_kWh=np.maximum(-g,0).mean(),within_0_1=(abs(g)<=.1).mean(),q01=np.quantile(g,.01),q05=np.quantile(g,.05),q10=np.quantile(g,.1),q25=np.quantile(g,.25),median=np.median(g),q75=np.quantile(g,.75),q90=np.quantile(g,.9),q95=np.quantile(g,.95),q99=np.quantile(g,.99),trim5=g[(g>=np.quantile(g,.05))&(g<=np.quantile(g,.95))].mean(),exactly_equal=np.isclose(g,0,atol=1e-9,rtol=0).mean())
        for h in [.10,.50,1,2,5]:
            add('gain_thresholds',cohort=tag,ref=ref,kWh=h,helped=(g>h).mean(),unchanged_band=(np.abs(g)<=h).mean(),harmed=(g< -h).mean())
        for h in [.10,.50,1,2,5]:
            new=(a>h)&(b<=h); lost=(a<=h)&(b>h); d=new.astype(float)-lost
            l,u=interval(f.panel,d)
            add('service_transitions',cohort=tag,ref=ref,tolerance_kWh=h,n=len(a),both_served=((a<=h)&(b<=h)).sum(),newly_served=new.sum(),lost_service=lost.sum(),both_unserved=((a>h)&(b>h)).sum(),net_pp=100*d.mean(),low_pp=100*l,high_pp=100*u)
        panel=pd.DataFrame({'g':g,'p':f.panel}).groupby('p').g.agg(['sum','count','mean'])
        loo=(g.sum()-panel['sum'])/(len(g)-panel['count'])
        add('stability',cohort=tag,ref=ref,clusters=len(panel),positive=int((panel['mean']>0).sum()),negative=int((panel['mean']<0).sum()),worst_unit=panel['mean'].min(),best_unit=panel['mean'].max(),leave_one_out_min=loo.min(),leave_one_out_max=loo.max())
    def slices(tag,f):
        # New all two-way groups, family tested jointly using in-group versus complement contrast.
        for keys in [*[(d,) for d in dims],*combinations(dims,2)]:
            for levels,sub in f.groupby(list(keys)):
                if not isinstance(levels,tuple):levels=(levels,)
                ix=f.index.isin(sub.index)
                if ix.all():continue
                key='/'.join(keys); lab='/'.join(map(str,levels))
                for ref in refs:
                    g=f[ref]-f.candidate;a=g[ix].mean();b=g[~ix].mean();eligible=min(ix.mean(),1-ix.mean())>=.05 and min(f.panel[ix].nunique(),f.panel[~ix].nunique())>=12
                    p=np.nan
                    if eligible:
                        infl=np.where(ix,(g-a)/ix.sum(),-(g-b)/(~ix).sum())
                        h=pd.Series(infl).groupby(f.panel.to_numpy()).sum().to_numpy()
                        K=len(h);se=np.sqrt(K/(K-1)*(h*h).sum())
                        if se>0:p=2*t.sf(abs((a-b)/se),K-1)
                    add('all_slices',cohort=tag,dimension=key,level=lab,ref=ref,n=int(ix.sum()),share=ix.mean(),mean_gain=a,other_gain=b,difference=a-b,p_raw=p,eligible=eligible,helped_over_point1=(g[ix]>.1).mean(),harmed_over_point1=(g[ix]<-.1).mean(),net_contribution_kWh_per_all=a*ix.mean())
    def add_fleet_fields(df,fleets):
        a,b,c,d,e=fleets[:,0],fleets[:,1],fleets[:,2],fleets[:,3],fleets[:,4]
        df['expected_demand']=e;df['actual_target']=d;df['expected_hours']=c/12;df['elapsed_hours']=(b-a)/12
        df['dwell_error']=pd.cut((c-(b-a))/12,[-np.inf,-2,2,np.inf],labels=['under_by_at_least_2h','within_2h','over_by_over_2h'],right=True).astype(str)
        df['demand_error']=pd.cut(e-d,[-np.inf,-3,3,np.inf],labels=['under_by_at_least_3kWh','within_3kWh','over_by_over_3kWh'],right=True).astype(str)
        df['phase']=fleets[:,10].astype(int);df['lag_steps']=fleets[:,8]
    def disjoint(f):
        early=f.arrival.eq('before10')&f.other_connected.eq('0to1')
        eve=f.arrival.eq('16to21')&f.dwell.eq('lt4')
        return np.select([early,eve],['early_low_traffic','evening_short'],'others')
    def partition(tag,f,which):
        for group,ix in f.groupby(which).groups.items():
            sub=f.loc[ix]
            for ref in refs:
                g=sub[ref]-sub.candidate;full=f[ref]-f.candidate
                l,u=interval(sub.panel,g)
                add('driver_attribution',cohort=tag,partition=which,level=group,ref=ref,n=len(sub),share=len(sub)/len(f),gain=g.mean(),ci_low=l,ci_high=u,contribution=g.sum()/len(f),fraction_of_net=g.sum()/full.sum() if abs(full.sum())>1e-6 else np.nan)
    def scenario_mix(f0,f1):
        for dimension in dims+['triage']:
            for ref in refs:
                a,b=[d.assign(g=d[ref]-d.candidate).groupby(dimension).g.agg(['mean','count']) for d in [f0,f1]]
                a,b=a.align(b)
                assert a.notna().all().all() and b.notna().all().all()
                w=a['count']/a['count'].sum();v=b['count']/b['count'].sum()
                mix=((v-w)*(a['mean']+b['mean'])/2).sum();within=((v+w)*(b['mean']-a['mean'])/2).sum()
                delta=(f1[ref]-f1.candidate).mean()-(f0[ref]-f0.candidate).mean()
                assert abs(mix+within-delta)<1e-10
                add('mix_decomposition',dimension=dimension,ref=ref,stress_minus_normal=delta,composition=mix,within=within)
    def pv(tag,df,metrics):
        for fac in metrics:
            h=df.groupby(fac,observed=True)
            for k,p in h:
                for ref in refs:
                    g=p[ref]-p.candidate
                    add('public_time',site=tag,period_type=fac,period=k,lag=p.lag.iat[0],ref=ref,n=len(p),weeks=p.panel.nunique(),gain=g.mean(),gain_over_point1=(g>.1).mean(),loss_over_point1=(g<-.1).mean())
    def coeffs(f):
        return [(f[ref]-f.candidate).to_numpy() for ref in refs]
    hold={};dev={}
    for s in splits:
        f=pd.read_csv(S/'inputs'/f'holdout_{s}.csv.gz');tune=pd.read_csv(S/'inputs'/f'dev_{s}.csv.gz')
        profile(s,f);profile('dev_'+s,tune)
        w=np.load(D/f'{s}_worlds.npz');rows=w['fleets'];meta=w['meta'];n,cap=rows.shape[:2]
        assert len(f)==n*cap and cap==8 and len(np.unique(meta[:,:3],axis=0))==n
        np.testing.assert_array_equal(f.panel,np.repeat(meta[:,0],cap))
        add_fleet_fields(f,rows.reshape(-1,rows.shape[2]))
        # Verify horizontal alignment against policy emissions, not only session count.
        y=np.load(D/'meter'/f'new_{s}.npz');np.testing.assert_array_equal(meta,y['meta'])
        for label,arm in [('base','mix'),('candidate','expand_8_4_5'),('plain_sllf','sLLF')]:
            outcome=y['outcomes'][:,list(y['names']).index(arm)]
            np.testing.assert_allclose((rows[:,:,3]-outcome[:,4:]).clip(0).ravel(),f[label],atol=1e-9)
        f['triage']=disjoint(f);hold[s]=f;dev[s]=tune
        for ref in refs:perf(s,f,ref)
        slices(s,f)
        for dim in ['triage','phase','lag_steps','demand_error','dwell_error']:partition(s,f,dim)
        panels=dict(np.load(D/f'panels_{s}.npz'))
        panels['budget_sLLF']=np.load(D/'sllf_matched'/f'assignments_{s}.npz')['ref_panels']
        metrics=['unmet','cost','service','tail','harm_share','violations']
        arms=[k for k in panels if 'diagnostics' not in k]
        scores=pd.DataFrame({k:panels[k][:,:6].mean(axis=0) for k in arms},index=metrics).T
        def nondom(x):
            z=x.to_numpy()
            return [not ((z<=v+1e-12).all(axis=1)&(z<v-1e-12).any(axis=1)).any() for v in z]
        transformed=scores.assign(service=-scores.service)
        front2=nondom(transformed[['unmet','cost']]);front4=nondom(transformed[['unmet','cost','service','tail']])
        for j,arm in enumerate(arms):
            add('policy_frontier',cohort=s,policy=arm,**scores.loc[arm].to_dict(),non_dominated_cost_energy=front2[j],non_dominated_four=front4[j])
        for ref,arm in [('base','mix'),('matched_sllf','budget_sLLF'),('plain_sllf','sLLF')]:
            np.testing.assert_allclose(scores.loc[arm,'unmet'],f[ref].mean(),atol=1e-6)
            np.testing.assert_allclose(scores.loc[arm,'service'],(f[ref]<=.5).mean(),atol=1e-9)
            delta=panels['meter_budget_only'][:,:6]-panels[arm][:,:6]
            for i,met in enumerate(metrics):
                l,u=interval(np.arange(len(delta)),delta[:,i]);add('policy_contrasts',cohort=s,ref=ref,metric=met,base=scores.loc[arm,met],candidate=scores.loc['meter_budget_only',met],delta=delta[:,i].mean(),ci_low=l,ci_high=u)
        # Pair-preserving meter on/off with identical price and expansion settings.
        off=panels['simple_diagnostics_expand_8_4_5'];on=panels['meter_budget_only'];base=panels['mix']
        for j,metric in enumerate(metrics):
            a=on[:,j]-off[:,j];b=off[:,j]-base[:,j]
            np.testing.assert_allclose(a+b,on[:,j]-base[:,j])
            for label,change in [('meter_on_given_tariff',a),('expansion_without_meter_vs_mix',b),('combined',a+b)]:
                l,u=interval(np.arange(len(a)),change);add('component_path',cohort=s,metric=metric,contrast=label,delta=change.mean(),ci_low=l,ci_high=u)
    scenario_mix(*hold.values())
    # Out-of-sample value of the four arrival-known covariates in forecasting individual benefit.
    devall=pd.concat(list(dev.values()),ignore_index=True)
    encoder=OneHotEncoder(handle_unknown='ignore',sparse_output=False).fit(devall[dims])
    X=encoder.transform(devall[dims])
    for ref in refs:
        y=(devall[ref]-devall.candidate).to_numpy()
        model=RandomForestRegressor(n_estimators=80,max_depth=5,min_samples_leaf=100,random_state=32017,n_jobs=1).fit(X,y)
        for s,f in hold.items():
            z=(f[ref]-f.candidate).to_numpy();p=model.predict(encoder.transform(f[dims]))
            r0=mean_squared_error(z,np.full(len(z),y.mean()));r=mean_squared_error(z,p)
            add('effect_prediction',cohort=s,ref=ref,train_mean=y.mean(),rmse_const=r0**.5,rmse_model=r**.5,r2_vs_test_mean=r2_score(z,p),mae=mean_absolute_error(z,p),harm_auc=roc_auc_score(z<-.1,-p))
            for k in ['bottom','top']:
                # Fixed development cutoffs, include tied feature profiles intact.
                thresh=np.quantile(model.predict(X),.2 if k=='bottom' else .8); inc=(p<=thresh if k=='bottom' else p>=thresh)
                l,u=interval(f.panel[inc],z[inc])
                add('effect_ranking',cohort=s,ref=ref,rank=k,cut=thresh,n=inc.sum(),share=inc.mean(),observed_gain=z[inc].mean(),ci_low=l,ci_high=u,harm_rate=np.mean(z[inc]<-.1))
    # Public data: named replay-day keys and vehicle slot; test both delay scenarios on the identical fleet.
    sites=[]
    for archive in ['field','boulder_clean']:
        keys=pd.read_csv(S/f'{archive}_keys.csv.gz',keep_default_na=False)
        z=np.load(S/f'{archive}.npz');fleet=z['fleet']; nn=z['n'];y=z['outcome']
        np.testing.assert_array_equal(keys.n,nn)
        unique=['site','day','station','lag'];assert not keys.duplicated(unique).any()
        active=np.arange(fleet.shape[1])[None,:]<nn[:,None]
        p=keys.loc[keys.index.repeat(nn)].reset_index(drop=True)
        p['slot']=np.broadcast_to(np.arange(fleet.shape[1]),active.shape)[active];p['panel']=p.week
        p['month']=p.day.str.slice(0,7);p['weekday']=pd.to_datetime(p.day).dt.dayofweek
        for col,i in [('base',0),('candidate',1),('plain_sllf',2),('matched_sllf',3)]:
            v=np.maximum(0,fleet[:,:,3]-y[:,i,4:])
            np.testing.assert_allclose((v*active).sum(1)/nn,y[:,i,0],atol=1e-7)
            p[col]=v[active]
        a=fleet[:,:,0];b=fleet[:,:,1];others=((a[:,:,None]>=a[:,None,:])&(a[:,:,None]<b[:,None,:])&active[:,None,:]).sum(2)-1
        for k,arr,cuts,vals in [('arrival',a%288/12,[10,15,16,21],['before10','10to15','15to16','16to21','after21']),('demand',fleet[:,:,4],[12,20],['lt12','12to20','ge20']),('dwell',fleet[:,:,2]/12,[4,8],['lt4','4to8','ge8']),('other_connected',others,[2,4],['0to1','2to3','ge4'])]:
            p[k]=np.asarray(vals)[np.digitize(arr[active],cuts)]
        p['triage']=disjoint(p)
        keyed=['site','day','station','slot']
        x=p.loc[p.lag.eq('sampled_capped')].set_index(keyed).sort_index()
        b=p.loc[p.lag.eq('ten_min')].set_index(keyed).sort_index()
        pd.testing.assert_index_equal(x.index,b.index); assert x.index.is_unique
        pd.testing.assert_frame_equal(x[dims],b[dims])
        # Independent check against the earlier public slice export, stratified by site, delay and bins.
        prev=pd.read_csv(S/'inputs'/f'public_{archive}.csv.gz')
        xx=['site','lag','panel',*dims]
        for val in [*refs,'candidate']:
            v1=p.groupby(xx)[val].agg(['sum','size']).sort_index();v2=prev.groupby(xx)[val].agg(['sum','size']).sort_index()
            np.testing.assert_allclose(v1,v2,atol=1e-8); assert v1.index.equals(v2.index)
        for (site,lag),f in p.groupby(['site','lag']):
            profile(site+'_'+lag,f);pv(site,f,['month','weekday']+(['station'] if site=='Boulder' else []))
            for ref in refs:perf(site+'_'+lag,f,ref)
            for dim in ['triage']:partition(site+'_'+lag,f,dim)
        for site in p.site.unique():
            sampled=x.xs(site,level='site'); fixed=b.xs(site,level='site')
            for ref in refs:
                a=(sampled[ref]-sampled.candidate);d=(fixed[ref]-fixed.candidate)
                l,u=interval(sampled.panel,d-a); base=a.mean();ten=d.mean()
                crossing=base/(base-ten) if base*ten<0 else np.nan
                add('delay_sensitivity',site=site,ref=ref,n=len(a),sampled_gain=base,ten_min_gain=ten,extra_gain_at_ten=ten-base,ci_low=l,ci_high=u,ten_min_mixture_break_even=crossing)
        sites.append(p)
    pub=pd.concat(sites,ignore_index=True)
    # Compare held-out normal and external cohorts under the same measured categories.
    for (site,lag),g in pub.groupby(['site','lag']):
        normal=hold['confirmation']
        for dims2 in [['arrival'],['demand'],['dwell'],['other_connected'],['arrival','other_connected'],['demand','dwell'],dims]:
            k='/'.join(dims2)
            h=normal.groupby(dims2).size();o=g.groupby(dims2).size()
            h,o=h.align(o,fill_value=0); u=h/h.sum();v=o/o.sum()
            tv=np.abs(u-v).sum()/2
            for ref in refs:
                gh=normal.assign(effect=normal[ref]-normal.candidate).groupby(dims2).effect.mean().reindex(h.index)
                go=g.assign(effect=g[ref]-g.candidate).groupby(dims2).effect.mean().reindex(h.index)
                overlap=(h>0)&(o>0); sub=v[overlap]/v[overlap].sum()
                pred=(sub*gh[overlap]).sum(); observed=(sub*go[overlap]).sum()
                ess_den=((sub**2)/h[overlap]).sum()
                add('transport',site=site,lag=lag,dimensions=k,ref=ref,total_variation=tv,target_supported_share=v[overlap].sum(),target_share_synth_cell_n_lt20=v[h<20].sum(),synthetic_reweight_ESS=1/ess_den,reweighted_sim_gain=pred,public_common_support_gain=observed,residual=observed-pred)
    # Overall confidence intervals for two public weighting schemes drawn over independent weeks within site.
    for lag,frame in pub.groupby('lag'):
        for ref in refs:
            samples=[];weights=[]
            for i,(site,f) in enumerate(frame.groupby('site')):
                ws=f.assign(g=f[ref]-f.candidate).groupby('panel').g.agg(['sum','size'])
                n=len(ws);b=np.random.default_rng(4481+i).multinomial(n,np.full(n,1/n),5000)
                samples.append((b@ws['sum'])/(b@ws['size']));weights.append(len(f))
            for mode,w in [('equal_sites',np.ones(len(weights))),('per_session',weights)]:
                g=np.average([float((j[ref]-j.candidate).mean()) for _,j in frame.groupby('site')],weights=w)
                j=np.average(samples,axis=0,weights=w);l,u=np.quantile(j,[.025,.975])
                add('public_weighting',lag=lag,ref=ref,weighting=mode,gain=g,ci_low=l,ci_high=u)
    # Main effects and all pairwise interactions in 2^4 design. Five training seeds are not five independent public test sets.
    fac=pd.read_csv(root/'twin_integrated/earlier_15min/factorial_80.csv')
    for col in ['normal_delta_kWh','stress_delta_kWh','Boulder2023_delta_kWh']:
        for order in [1,2]:
            for ks in combinations('CTGD',order):
                vals=[]
                for seed,f in fac.groupby('seed'):
                    assert len(f)==16 and not f.duplicated(list('CTGD')).any()
                    # Classical two-factor difference-in-differences after marginalizing remaining factors.
                    sign=np.prod([2*f[k]-1 for k in ks],axis=0)
                    vals.append((2**order)*np.mean(sign*f[col]))
                add('factorial_effects',dataset_metric=col,factors=''.join(ks),mean_delta=np.mean(vals),seed_min=np.min(vals),seed_max=np.max(vals))
    # Holm family across all eligible main and pairwise interactions, two regimes and three baselines.
    tab=pd.DataFrame(tables['all_slices']);p=tab.p_raw.dropna().sort_values()
    tab['p_holm']=np.nan
    tab.loc[p.index,'p_holm']=np.minimum(1,np.maximum.accumulate(p.to_numpy()*np.arange(len(p),0,-1)))
    tab['tests_in_family']=len(p);tables['all_slices']=tab.to_dict('records')
    # Predict a substantial harm probability using arrival-known features only. Fit exclusively on development data.
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import brier_score_loss
    for ref in refs[:2]:
        ydev=(devall[ref]-devall.candidate<-.1).to_numpy()
        cl=RandomForestClassifier(n_estimators=80,max_depth=5,min_samples_leaf=100,random_state=7731,n_jobs=1).fit(X,ydev)
        frames={**hold,**{str(k[0])+'_'+str(k[1]):f for k,f in pub.groupby(['site','lag'])}}
        for tag,f in frames.items():
            y=f[ref]-f.candidate<-.1;pred=cl.predict_proba(encoder.transform(f[dims]))[:,1]
            bs=brier_score_loss(y,pred);null=brier_score_loss(y,np.repeat(np.mean(ydev),len(y)))
            band=np.digitize(pred,np.arange(.10,1,.10)); bins=[]
            for val in np.unique(band):
                ix=band==val;bins.append(ix.mean()*abs(y[ix].mean()-pred[ix].mean()))
                add('risk_reliability',cohort=tag,ref=ref,bin_left=val/10,n=ix.sum(),predicted=pred[ix].mean(),observed=y[ix].mean())
            add('harm_prediction',cohort=tag,ref=ref,n=len(y),harm_rate=y.mean(),estimated_rate=pred.mean(),brier=bs,brier_development_rate=null,brier_skill=1-bs/null,harm_auc=roc_auc_score(y,pred),ece_fixed10=sum(bins))
    # Match uncertainty with calendar autocorrelation. Four-week circular blocks within each fixed site,
    # including calendar weeks with no qualifying sessions. Weighting interval conditional on these four sites.
    for lag,frame in pub.groupby('lag'):
        for ref in refs:
            means=[];boot=[];weights=[]
            for i,(site,f) in enumerate(frame.groupby('site')):
                label=pd.to_datetime(f.panel.str.split('/').str[0])
                w=f.assign(g=f[ref]-f.candidate,weekdate=label).groupby('weekdate').g.agg(['sum','count'])
                w=w.reindex(pd.date_range(w.index.min(),w.index.max(),freq='7D'),fill_value=0)
                n=len(w);gen=np.random.default_rng(4810+i)
                idx=(gen.integers(n,size=(5000,(n+3)//4,1))+np.arange(4)[None,None,:]).reshape(5000,-1)[:,:n]%n
                den=w['count'].to_numpy()[idx].sum(1); assert den.min()>0
                b=w['sum'].to_numpy()[idx].sum(1)/den
                boot.append(b);means.append(w['sum'].sum()/len(f));weights.append(len(f))
            for method,wt in [('equal_sites',np.ones(4)),('per_session',weights)]:
                v=np.average(boot,axis=0,weights=wt);l,u=np.quantile(v,[.025,.975]);add('four_week_blocks',lag=lag,ref=ref,weighting=method,gain=np.average(means,weights=wt),ci_low=l,ci_high=u)
    # Implied marginal price per additional charging goal reached (not an observed valuation).
    for s in splits:
        ct=pd.DataFrame(tables['policy_contrasts']).query('cohort==@s')
        for ref in refs:
            delta=ct.query('ref==@ref').set_index('metric').delta
            add('economics',cohort=s,ref=ref,extra_dollars_per_session=delta.cost,service_pp=delta.service*100,net_dollars_per_extra_served=delta.cost/delta.service,mean_kWh_saved=-delta.unmet)
    # Forecast/observation components: controlled synthetic conditions, actual traces, and unequal trace length.
    acc=pd.read_csv(root/'twin_integrated/results/acceptance.csv')
    for (k,m),f in acc.groupby(['condition','method']):
        add('observer_conditions',condition=k,method=m,runs=len(f),mae=f.mae_A.mean(),nll=f.nll.mean(),coverage80=f.coverage80.mean(),coverage_error_pp=(f.coverage80.mean()-.8)*100,width_A=f.width_A.mean())
    for k,f in acc.groupby('condition'):
        h=f.groupby('method').mean(numeric_only=True).mae_A
        add('observer_ablations',condition=k,point_with_clock=h.filter_c0_t1,censored_with_clock=h.filter_c1_t1,censored_without_clock=h.filter_c1_t0,benefit_censor=h.filter_c0_t1-h.filter_c1_t1,benefit_clock_given_censor=h.filter_c1_t0-h.filter_c1_t1)
    tele=pd.read_csv(root/'twin_integrated/results/telemetry_models.csv')
    for (period,method),d in tele.groupby(['site_period','method']):
        add('telemetry_trace_weights',period=period,method=method,traces=len(d),windows=d.windows.sum(),window_weighted_mae=np.average(d.mae_next_measured_A,weights=d.windows),trace_weighted_mae=d.mae_next_measured_A.mean(),trace_p90_mae=d.mae_next_measured_A.quantile(.9))
    curr=pd.read_csv(root/'twin_complete/results/current.csv')
    paired=pd.read_csv(root/'twin_complete/results/current_paired.csv')
    curr=curr.merge(paired,on=['site','horizon','slice','model'],validate='one_to_one')
    tables['historical_current_horizons']=curr.to_dict('records')
    # The earlier locked slice study already tests within-slice gains as well as differences from all other vehicles.
    for filename, key in [('synthetic_slices','prior_locked_slices'),('heldout_heterogeneity','prior_holm'),('public_slices','public_locked_slices')]:
        tables[key]=pd.read_csv(S/(filename+'.csv')).to_dict('records')
    # Public operating metrics for the mean-shortage candidate under identical modeled tariffs.
    ext=pd.concat([pd.read_csv(D/'meter_budget_external'/p) for p in ['field_results.csv','boulder_clean_results.csv']])
    tables['public_cost_service']=ext.to_dict('records')

    for name,data in tables.items():pd.DataFrame(data).to_csv(out/(name+'.csv'),index=False)
    print({k:len(v) for k,v in tables.items()})


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "inputs"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).parent / "tables"
    main(root, out)
