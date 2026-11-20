"""Paired vehicle subgroup analysis. Select extreme intersections on old data only."""
from itertools import combinations,product
from pathlib import Path
import json
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; REV=ROOT/'twin_dispatch_revision'
DIMS={'arrival':['before10','10to15','15to16','16to21','after21'],
      'demand':['lt12','12to20','ge20'],'dwell':['lt4','4to8','ge8'],'other_connected':['0to1','2to3','ge4']}
DIMVAL={k:v for v,keys in DIMS.items() for k in keys}
MODEL='expand_8_4_5';SECOND='expand_2_0_7'

def subjects(f,n,panel,base,candidate):
    days,cap,_=f.shape
    active=np.arange(cap)[None,:]<n[:,None]
    a=f[:,:,0];dep=f[:,:,1]
    # At vehicle i's arrival, count everyone connected, including simultaneous arrivals and excluding itself.
    others=((a[:,:,None]>=a[:,None,:])&(a[:,:,None]<dep[:,None,:])&active[:,None,:]).sum(2)-1
    hr=(a%288)/12
    labels={'arrival':np.digitize(hr,[10,15,16,21]),'demand':np.digitize(f[:,:,4],[12,20]),
            'dwell':np.digitize(f[:,:,2]/12,[4,8]),'other_connected':np.digitize(others,[2,4])}
    df={k:np.asarray(DIMS[k])[v[active]] for k,v in labels.items()}
    df['panel']=np.broadcast_to(np.asarray(panel)[:,None],(days,cap))[active]
    for name,out in [('base',base),('candidate',candidate)]:
        gap=np.maximum(0,f[:,:,3]-out[:,4:])
        np.testing.assert_allclose((gap*active).sum(1)/n,out[:,0],atol=1e-5)
        df[name]=gap[active]
    return pd.DataFrame(df)

def get_sim(s,tune):
    if tune:
        w=np.load(ROOT/'twin_integrated/data'/f'{s}_worlds.npz')
        ids=np.where(w['meta'][:,0]<16)[0]
    else:
        w=np.load(REV/f'{s}_worlds.npz'); ids=np.arange(len(w['meta']))
    z=np.load(REV/'meter'/f'{"tune" if tune else "new"}_{s}.npz')
    np.testing.assert_array_equal(w['meta'][ids],z['meta'])
    names=list(z['names']); o=z['outcomes'];f=w['fleets'][ids];n=np.full(len(f),8)
    d=subjects(f,n,z['meta'][:,0],o[:,names.index('mix')],o[:,names.index(MODEL)])
    reference=np.clip(f[:,:,3]-o[:,names.index('sLLF'),4:],0,None)
    d['plain_sllf']=reference.ravel()
    if tune:
        spec=json.loads((REV/'sllf_matched/locked.json').read_text()); frac=spec['first_probability']
        choices=['_'.join(map(str,a)) for a in spec['day_rules']]
        standard=np.load(REV/f'tune_{s}.npz'); cn=list(standard['names'])
        np.testing.assert_array_equal(standard['meta'],z['meta'])
        curves=[np.maximum(0,f[:,:,3]-standard['outcomes'][:,cn.index(arm),4:]) for arm in choices]
        d['matched_sllf']=(frac*curves[0]+(1-frac)*curves[1]).ravel()
    if not tune:
        zz=np.load(REV/'sllf_matched'/f'assignments_{s}.npz')
        for key,arr in [('matched_sllf',zz['outcomes']),('previous',np.load(REV/f'old_{s}.npz')['old']),
                        ('guarded',o[:,names.index(SECOND)])]:
            d[key]=np.maximum(0,f[:,:,3]-arr[:,4:]).ravel()
    return d

def mask(df,group):
    result=np.ones(len(df),dtype=bool)
    for v in group:result &= df[DIMVAL[v]].to_numpy()==v
    return result

def find_groups():
    frames=[get_sim(s,True) for s in ['confirmation','stress']]
    rows=[]
    for a,b in combinations(DIMS,2):
        for pair in product(DIMS[a],DIMS[b]):
            stats=[]
            for f in frames:
                ix=mask(f,pair)
                if ix.mean()<.05 or f.loc[ix,'panel'].nunique()<12:break
                stats.extend([float(ix.mean())]+[float((f.loc[ix,ref]-f.loc[ix,'candidate']).mean()) for ref in ['base','matched_sllf','plain_sllf']])
            if len(stats)==8: rows.append([*pair,*stats])
    candidates=pd.DataFrame(rows,columns=['bin_a','bin_b','normal_share','normal_gain','normal_matched','normal_standard','stress_share','stress_gain','stress_matched','stress_standard'])
    candidates.to_csv(HERE/'development_candidates.csv',index=False)
    gain=candidates[['normal_gain','stress_gain']]
    best=candidates.loc[gain.min(axis=1).idxmax()];worst=candidates.loc[gain.max(axis=1).idxmin()]
    locked={k:[r.bin_a,r.bin_b] for k,r in [('benefit',best),('harm',worst)]}
    both=candidates.loc[candidates[['normal_gain','stress_gain','normal_matched','stress_matched','normal_standard','stress_standard']].min(axis=1).idxmax()]
    locked['robust']=[both.bin_a,both.bin_b]
    (HERE/'slice_lock.json').write_text(json.dumps(locked,indent=2))
    return locked

def summarize(df,groups,comparisons,seed,cohort):
    pp,codes=np.unique(df.panel,return_inverse=True);g=len(pp)
    totals=lambda data:np.bincount(codes,weights=data,minlength=g)
    w=np.random.default_rng(seed).multinomial(g,np.full(g,1/g),size=10000)
    rows=[]; tests=[]
    for group in groups:
        inc=mask(df,group); members=int(inc.sum())
        if not members:continue
        num=totals(inc);den=w@num; use=den>0
        for label,reference,candidate in comparisons:
            base=df[reference].to_numpy(); pred=df[candidate].to_numpy();gain=base-pred
            sums=totals(gain*inc);obs=sums.sum()/members
            q=np.quantile((w[use]@sums)/den[use],[.025,.975])
            comp=np.nan;cl=np.nan;ch=np.nan
            if members<len(df):
                rest=totals(~inc); other=totals(gain*(~inc)); otherden=w@rest;use2=use&(otherden>0)
                comp=obs-other.sum()/rest.sum()
                cl,ch=np.quantile((w[use2]@sums)/den[use2]-(w[use2]@other)/otherden[use2],[.025,.975])
            baseline=base[inc].mean()
            if cohort not in ['confirmation','stress']:
                if members<30 or (num>0).sum()<8:
                    q[:]=np.nan;cl=ch=np.nan
                if members<len(df) and ((len(df)-members)<30 or (totals(~inc)>0).sum()<8):cl=ch=np.nan
            rows.append([cohort,' & '.join(group) or 'all',label,members,members/len(df),int((num>0).sum()),g,baseline,pred[inc].mean(),obs,q[0],q[1],100*obs/baseline if baseline>1e-9 else np.nan,np.mean(gain[inc]>.1),np.mean(gain[inc]<-.1),comp,cl,ch])
            if label in ['vs_mix','vs_matched_sllf','vs_standard_sllf'] and len(group)>0 and cohort in ['confirmation','stress']:
                # Cluster influence-function t test for the difference of two ratio means.
                from scipy.stats import t
                rest=totals(~inc);other=totals(gain*(~inc));other_avg=other.sum()/rest.sum()
                influence=(sums-obs*num)/members-(other-other_avg*rest)/rest.sum()
                se=np.sqrt(g/(g-1)*np.square(influence).sum())
                scale=np.sqrt(g/(g-1)*np.square((sums-obs*num)/members).sum())
                tests.append([cohort,' & '.join(group),label,'slice_benefit',obs,scale,float(2*t.sf(abs(obs/scale),df=g-1)) if scale else np.nan])
                tests.append([cohort,' & '.join(group),label,'versus_complement',comp,se,float(2*t.sf(abs(comp/se),df=g-1)) if se else np.nan])
    cols=['cohort','slice','comparison','sessions','share','clusters_with_slice','total_clusters','baseline_unmet','candidate_unmet','mean_gain_kWh','ci_low','ci_high','relative_gain_pct','helped_over_0.1','harmed_over_0.1','gain_minus_complement','contrast_ci_low','contrast_ci_high']
    return pd.DataFrame(rows,columns=cols),tests

def main():
    lock=find_groups(); batches=[];tests=[]
    groups=list(dict.fromkeys([()]+[(v,) for bins in DIMS.values() for v in bins]+[tuple(v) for v in lock.values()]))
    for i,s in enumerate(['confirmation','stress']):
        df=get_sim(s,False)
        comps=[('vs_mix','base','candidate'),('vs_matched_sllf','matched_sllf','candidate'),('vs_standard_sllf','plain_sllf','candidate'),('vs_previous','previous','candidate'),('previous_vs_mix','base','previous'),('guarded_vs_mix','base','guarded')]
        tmp,tt=summarize(df,groups,comps,126457+i,s);batches.append(tmp);tests.extend(tt)
        for bins in DIMS.values():
            single=tmp[(tmp.comparison=='vs_mix')&tmp.slice.isin(bins)]
            allrow=tmp[(tmp.comparison=='vs_mix')&(tmp.slice=='all')].iloc[0]
            assert single.sessions.sum()==len(df)
            np.testing.assert_allclose(np.average(single.mean_gain_kWh,weights=single.sessions),allrow.mean_gain_kWh,atol=1e-10)
    confirm=pd.DataFrame(tests,columns=['cohort','slice','comparison','estimand','effect','cluster_se','p_raw'])
    order=np.argsort(confirm.p_raw.to_numpy()); adj=np.empty(len(confirm))
    adj[order]=np.minimum(1,np.maximum.accumulate(confirm.p_raw.to_numpy()[order]*np.arange(len(confirm),0,-1)))
    confirm['p_holm']=adj;confirm.to_csv(HERE/'heldout_heterogeneity.csv',index=False)
    pd.concat(batches).to_csv(HERE/'synthetic_slices.csv',index=False)
    pubs=[]
    for split in ['field','boulder_clean']:
        k=pd.read_csv(HERE/f'{split}_keys.csv.gz',keep_default_na=False)
        z=np.load(HERE/f'{split}.npz'); y=z['outcome'];f=z['fleet'];n=z['n']
        for (site,lag),sub in k.groupby(['site','lag']):
            idx=sub.index;key=f'{site}_{lag}';d=subjects(f[idx],n[idx],sub.week.to_numpy(),y[idx,0],y[idx,1])
            ok=(np.arange(f.shape[1])[None,:]<n[idx,None])
            for label,op in [('plain_sllf',2),('matched_sllf',3)]:
                deficit=np.maximum(0,f[idx,:,3]-y[idx,op,4:])
                d[label]=deficit[ok]
                np.testing.assert_allclose((deficit*ok).sum(1)/n[idx],y[idx,op,0],atol=1e-6)
            tb,_=summarize(d,groups,[('vs_mix','base','candidate'),('vs_matched_sllf','matched_sllf','candidate'),('vs_standard_sllf','plain_sllf','candidate')],126459,key)
            refname='field_results.csv' if split=='field' else 'boulder_clean_results.csv'
            rr=pd.read_csv(REV/'meter_budget_external'/refname)
            a=rr[(rr.site==site)&(rr.lag==lag)&(rr.metric=='unmet')].iloc[0]
            np.testing.assert_allclose(tb[(tb.slice=='all')&(tb.comparison=='vs_mix')].mean_gain_kWh,-a.delta,atol=1e-7)
            pubs.append(tb)
    pd.concat(pubs).to_csv(HERE/'public_slices.csv',index=False)
    print(lock)
if __name__=='__main__':main()
