"""Paired panel inference, disjoint selection, locked primary endpoint, matched-risk and information diagnostics."""
import argparse, hashlib, json, time
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from policies import (ROOT,OUT,WORK,SEEDS,MENUS,MODES,PEN,QUERIES,stage,train,read,base_samples,outcome,old_query,old_actions,
                      applied,key,FIX,NAMES)
META=['unmet','cost','met','peak','violations','solves','harm01','harm05','benefit01','positive_harm','positive_benefit','panel_tail10','H_queries','P_queries','fixed_fraction']
def tail(a,frac=.10):
    z=a.reshape(len(a),-1);k=z.shape[1]*frac;j=int(np.floor(k));r=k-j
    u=np.partition(z,z.shape[1]-j-1,axis=-1)[:,-j-1:]
    return (u.sum(-1)-(1-r)*u.min(-1))/k
@lru_cache(None)
def weights(n,seed=32919):
    return np.random.default_rng(seed).multinomial(n,np.full(n,1/n),size=4000)/n
def ci(v):
    draws=weights(len(v))@v
    return (float(v.mean()),*np.quantile(draws,[.025,.975]))
def one_stats(y,gaps,q,a,ref):
    m=outcome(y,q,a).mean(1);v=outcome(gaps,q,a)-ref;z=v.reshape(len(v),-1)
    return np.column_stack([m,(z>.1).mean(1),(z>.5).mean(1),(z<-.1).mean(1),np.maximum(z,0).mean(1),np.maximum(-z,0).mean(1),tail(z),(q==1).sum(1),(q==2).sum(1),(a==FIX).mean(1)])
def evaluate(split,m,lock=None):
    policies,qs,acts=stage(split,m);d=read(split,['y','gap']);y=d['y'];gap=d['gap'];fq,fa=policies['fixed'][0];ref=outcome(gap,fq,fa)
    stats={n:np.stack([one_stats(y,gap,q,a,ref) for q,a in v]).mean(0) for n,v in policies.items()}
    names=list(stats);vals=np.array(list(stats.values()));bench=stats['fixed']
    df=summary(split,names,vals,stats['fixed'],stats['old38'])
    if lock is None:return df
    # Predefined logical comparisons. Positive is improvement for paired gain; 26-loss is separately reported.
    primary=lock['primary'];safe=lock['protected'];comparisons=[]
    def contrast(category,c,b):
        diff=stats[b][:,0]-stats[c][:,0];cost=stats[c][:,1]-stats[b][:,1];harm=stats[c][:,6]-stats[b][:,6]
        comparisons.append([split,category,c,b,*ci(diff),*ci(cost),*ci(harm)])
    for label in (primary,safe,'old38','old26'):
        contrast('fixed',label,'fixed');contrast('old38',label,'old38')
    facts=[]
    for menu in MENUS:
        for qry in QUERIES:
            for mode in MODES:
                for p in PEN:
                    nm=key((menu,qry,mode,p))
                    if menu==26:
                        other=key((38,qry,mode,p));dlt=stats[nm][:,0]-stats[other][:,0];upper=np.quantile(weights(len(dlt))@dlt,.95)
                        facts.append((split,qry,mode,p,dlt.mean(),upper,upper<.002))
    pd.DataFrame(facts,columns='split query rank penalty lost_kwh upper95 pass_margin'.split()).to_csv(OUT/(split+'_noninferiority.csv'),index=False)
    for v in (primary,safe,'old38'):
        if v=='old38':continue
        menu,query,mode,pen=v.split('|');menu=int(menu);pen=0 if float(pen)==0 else float(pen)
        contrast('query_vs_dispersion',v,key((menu,'dispH',mode,pen)))
        contrast('H_or_P_vs_H',key((menu,'valueHP',mode,pen)),key((menu,'valueH',mode,pen)))
        contrast('rank_vs_raw',v,key((menu,query,'raw',pen)))
        contrast('risk_penalty',v,key((menu,query,mode,0)))
        contrast('rerank_training_weight',key((menu,query,'k5',pen)),key((menu,query,'k5_plain',pen)))
        contrast('rerank_future_days',key((menu,query,'k5',pen)),key((menu,query,'k5_day1',pen)))
    for qname in ('valueH','valueHP'):
        A,B,C,D=[key((38,q,mo,0)) for q,mo in [('dispH','raw'),(qname,'raw'),('dispH','k5'),(qname,'k5')]]
        for category,c,b in [('query_given_raw',B,A),('query_given_rerank',D,C),('rerank_given_dispH',C,A),('rerank_given_value',D,B)]:contrast(category,c,b)
        dif=(stats[B][:,0]-stats[D][:,0])-(stats[A][:,0]-stats[C][:,0])
        comparisons.append([split,'interaction_'+qname,D,A,*ci(dif),*[np.nan]*6])
    for k in ('k1','k3','k5','k5_plain','k5_day1'):
        contrast('rank_control',key((38,'valueHP',k,0)),key((38,'valueHP','raw',0)))
    contrast('vehicle_protection',safe,primary)
    pd.DataFrame(comparisons,columns='split contrast candidate comparator gain lo hi add_cost cost_lo cost_hi extra_harm01 harm_lo harm_hi'.split()).to_csv(OUT/(split+'_contrasts.csv'),index=False)
    dframe=pd.DataFrame(vals.reshape(-1,len(META)),columns=META)
    dframe.insert(0,'panel',np.tile(np.arange(len(y)),len(names)));dframe.insert(0,'policy',np.repeat(names,len(y)))
    dframe.to_csv(OUT/(split+'_panels.csv.gz'),index=False)
    # Cohort-level expected shortfall: for the old rule a randomly assigned run seed is uniformly weighted.
    tailrows=[];logs=[];samples={}
    for label in dict.fromkeys(['fixed','old38','old26',primary,safe]):
        selections=policies[label]
        for comparator in ('fixed','old38'):
            refs=policies[comparator]
            pieces=[]
            # Same old seed in old-versus-old comparisons. Conditional on vehicle, compare candidate to each reference seed.
            pairs=list(zip(selections,refs)) if len(selections)==len(refs) else [(a,b) for a in selections for b in refs]
            for (q,a),(bq,ba) in pairs:pieces.append((outcome(gap,q,a)-outcome(gap,bq,ba)).ravel())
            delta=np.concatenate(pieces);tailrows.append((split,label,comparator,delta.size,len(ref.flatten()),*(float((delta>e).mean()) for e in (.1,.5)),float((delta<-.1).mean()),float(tail(delta[None,:])[0]),float(delta.mean())))
        for run,(q,a) in enumerate(selections):
            gsel=outcome(gap,q,a);samples[label+'_'+str(run)]=gsel
            for panel in range(len(q)):
                for case in range(8):logs.append((label,run,panel,case,int(q[panel,case]),NAMES[a[panel,case]]))
    np.savez_compressed(OUT/(split+'_locked_vehicle_outcomes.npz'),**samples)
    pd.DataFrame(tailrows,columns='split policy comparator paired_entries unique_vehicle_slots harm01 harm05 benefit01 cohort_CVaR10 signed_mean'.split()).to_csv(OUT/(split+'_vehicle.csv'),index=False)
    pd.DataFrame(logs,columns='policy seed_index panel case view action'.split()).to_csv(OUT/(split+'_locked_actions.csv.gz'),index=False)
    late=[];x=read(split,['x'])['x']
    rng=np.random.default_rng([60284,0 if split=='test' else 1]);timing=rng.random(fq.shape)
    for prob in (1.,.75,.5):
        cq=np.where(timing<prob,fq,0);f=outcome(y,cq,fa).mean(1);og=old_actions(m['old'],x,cq)
        ogm=np.mean([outcome(y,cq,i).mean(1) for i in og],axis=0)
        for label in dict.fromkeys([primary,safe]):
            ms,qn,mo,pp=label.split('|');q=np.where(timing<prob,qs[qn],0);a=applied(acts[(int(ms),mo,float(pp))],q)
            val=outcome(y,q,a).mean(1)
            late.append((split,label,prob,np.mean((q>0).sum(1)),*ci(f[:,0]-val[:,0]),*ci(ogm[:,0]-val[:,0]),*ci(val[:,1]-f[:,1])))
    pd.DataFrame(late,columns='split policy ontime mean_replies gain_vs_fixed lo hi gain_vs_old lo_old hi_old add_cost cost_lo cost_hi'.split()).to_csv(OUT/(split+'_latency.csv'),index=False)
    return df
def summary(split,names,vals,fixed,old):
    n=vals.shape[1];cols={'gain_fixed':fixed[None,:,0]-vals[:,:,0],'cost_fixed':vals[:,:,1]-fixed[None,:,1],'gain_old':old[None,:,0]-vals[:,:,0]}
    v=pd.DataFrame(vals.mean(1),columns=META);v.insert(0,'policy',names);v.insert(0,'split',split)
    for name,x in cols.items():
        dist=weights(n)@x.T;v[name]=x.mean(1);v[name+'_lo']=np.quantile(dist,.025,axis=0);v[name+'_hi']=np.quantile(dist,.975,axis=0)
    return v
def choose():
    m=joblib.load(WORK/'models.joblib') if (WORK/'models.joblib').exists() else train()
    dev=evaluate('dev',m);cal=evaluate('cal',m)
    dev.to_csv(OUT/'dev_policies.csv',index=False);cal.to_csv(OUT/'cal_policies.csv',index=False)
    eligible=set(cal.loc[(cal.cost_fixed_hi<=.02)&(cal.violations==0),'policy'])
    v=dev[dev.policy.isin(eligible)&dev.policy.str.contains(r'\|',regex=True)].copy()
    v['pen']=v.policy.str.split('|',regex=False).str[-1].astype(float)
    v['size']=v.policy.str.split('|',regex=False).str[0].astype(int)
    normal=v[v.pen==0].sort_values(['unmet','size','policy']).iloc[0]
    protect=v[v.gain_fixed>=.9*normal.gain_fixed].sort_values(['harm01','unmet','size','policy']).iloc[0]
    lock={'primary':normal.policy,'protected':protect.policy,'eligible_count':len(v),'total_candidates':len(dev)-3,'primary_dev_gain':normal.gain_fixed,'primary_cal_cost_hi':float(cal[cal.policy.eq(normal.policy)].cost_fixed_hi.iloc[0]),'protected_dev_gain':protect.gain_fixed,'protected_dev_harm':protect.harm01}
    path=ROOT/'locks'/'policies.json';path.write_text(json.dumps(lock,indent=2));(ROOT/'locks'/'policies.sha256').write_text(hashlib.sha256(path.read_bytes()).hexdigest()+'  policies.json\n')
    print('locked',lock,flush=True)
def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['choose','test']);a=parser.parse_args()
    if a.mode=='choose':choose();return
    path=ROOT/'locks'/'policies.json';assert hashlib.sha256(path.read_bytes()).hexdigest()==(ROOT/'locks'/'policies.sha256').read_text().split()[0];lock=json.loads(path.read_text())
    models=joblib.load(WORK/'models.joblib')
    for split in ('test','stress'):
        df=evaluate(split,models,lock);df.to_csv(OUT/(split+'_policies.csv'),index=False);print('done',split,flush=True)
if __name__=='__main__':main()
