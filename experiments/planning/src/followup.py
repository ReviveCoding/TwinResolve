import argparse,hashlib,json,multiprocessing as mp
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import banks4 as b
from policies import (ROOT,OUT,WORK,flatstate,ids_for,re_scores,queries,query_features,old_actions,
                      old_query,applied,outcome,FIX,base_samples)
from evaluate4 import ci,weights,one_stats,META,tail
OPT='38|valueHP|k5|0';SAFE='38|dispH|k1|0.05';BASE='old38'; NS=60921741
D=WORK/'replication'; L=ROOT/'locks'/'mix_choices.json'
def lock():
    rows=[];groups={}
    for split in ('test','stress'):
        p=pd.read_csv(OUT/(split+'_panels.csv.gz'))
        groups[split]={m:p[p.policy.eq(m)].sort_values('panel').set_index('panel') for m in (OPT,SAFE,BASE,'fixed')}
    for gain in (0,.25,.5,.75,1):
        for safe in (0,.25,.5,.75,1):
            old=1-gain-safe
            if old<0:continue
            coef=(gain,safe,old)
            for sp,d in groups.items():
                M=sum(w*d[m][['unmet','cost','harm01']] for m,w in zip((OPT,SAFE,BASE),coef))
                cost=ci((M.cost-d['fixed'].cost).to_numpy());inc=(M.harm01-d[BASE].harm01).mean()
                rows.append((gain,safe,old,sp,(d['fixed'].unmet-M.unmet).mean(),cost[2],inc))
    df=pd.DataFrame(rows,columns='efficient protected old split gain cost_hi harm_change'.split());df.to_csv(OUT/'mix_selection.csv',index=False)
    agg=df.groupby(['efficient','protected','old']).agg(min_gain=('gain','min'),max_cost=('cost_hi','max'),max_harm=('harm_change','max')).reset_index()
    ok=agg[agg.max_cost<=.02];locks={}
    for key,slab in [('efficiency_mix',ok),('harm_capped_mix',ok[ok.max_harm<=1e-12])]:
        v=slab.sort_values(['min_gain','max_cost'],ascending=[False,True]).iloc[0];locks[key]=v[['efficient','protected','old']].to_list()
    L.write_text(json.dumps(locks,indent=2));print('mixtures locked',locks,flush=True)
    (ROOT/'locks'/'mix_choices.sha256').write_text(hashlib.sha256(L.read_bytes()).hexdigest()+'  mix_choices.json\n')
def build():
    save=b.WORK;b.WORK=D;b.NS=NS;D.mkdir(exist_ok=True);b.build()
    with mp.get_context('fork').Pool(6,initializer=b.init) as pool:
        for stage,n in [('test',160),('stress',64)]:
            z=b.STAGES.index(stage)
            for _ in pool.imap_unordered(b.task,[(z,g) for g in range(n) if not (D/stage/f'{g:04}.npz').exists()]):pass
            print('new independent banks',stage,n,flush=True)
    b.WORK=save
def chosen(model,s,score,k,pen=0,risks=None):
    ids,mask=ids_for(score,38,k);u=re_scores(model,s,score,ids,mask)
    if pen:u-=pen*np.take_along_axis(risks,ids,axis=1)
    return ids[np.arange(len(s)),u.argmax(1)].reshape(-1,8,3)
def eval_all():
    assert hashlib.sha256(L.read_bytes()).hexdigest()==(ROOT/'locks'/'mix_choices.sha256').read_text().split()[0]
    locks=json.loads(L.read_text());m=joblib.load(WORK/'models.joblib');rows=[];details=[];quotas=[];vs=[]
    for split,n in [('test',160),('stress',64)]:
        data={k:[] for k in ('x','y','gap')}
        for g in range(n):
            with np.load(D/split/f'{g:04}.npz') as f:
                for k in data:data[k].append(f[k])
        x,y,gs=[np.stack(v) for v in data.values()];s=flatstate(x);score=m['model'].predict(s);risks=m['risk'].predict(s)
        effa=chosen(m['pairs']['weighted'],s,score,5);safea=chosen(m['pairs']['weighted'],s,score,1,.05,risks)
        plans=base_samples(m,x);q=queries(m,x)['valueHP'];qq=old_query(x);base=plans[BASE];sp=(qq,applied(safea,qq));ep=(q,applied(effa,q));plans.update({'protect':[sp],'efficient':[ep]})
        rng=np.random.default_rng([870114,0 if split=='test' else 1]);assign=rng.random(n)
        for name,(p,r,old) in locks.items():
            branch=np.where(assign<p,0,np.where(assign<p+r,1,2));li=[]
            for oq,oa in base:
                v=np.where(branch[:,None]==0,ep[0],np.where(branch[:,None]==1,sp[0],oq))
                a=np.where(branch[:,None]==0,ep[1],np.where(branch[:,None]==1,sp[1],oa));assert ((v>0).sum(1)==4).all()
                li.append((v,a))
            plans[name]=li;quotas.append((split,name,*np.bincount(branch,minlength=3)))
        vals=m['query'].predict(query_features(x)).reshape(n,8,2);priority=np.where(q>0,vals[...,1]-vals[...,0],-np.inf)
        for k in [0,1,2,4]:
            v=(q>0).astype(int)
            if k:np.put_along_axis(v,np.argsort(-priority,axis=1,kind='stable')[:,:k],2,axis=1)
            assert ((v==2).sum(1)==k).all();plans['forceP'+str(k)]=[(v,applied(effa,v))]
        f=outcome(gs,*plans['fixed'][0]);stats={name:np.stack([one_stats(y,gs,v,a,f) for v,a in policies]).mean(0) for name,policies in plans.items()}
        for name,z in stats.items():
            for i,zrow in enumerate(z):details.append([split,name,i,*zrow])
            ds=np.concatenate([(outcome(gs,v,a)-f).ravel() for v,a in plans[name]])
            for comparator in ('fixed','old38','forceP0'):
                ref=stats[comparator];vs.append((split,name,comparator,*ci(ref[:,0]-z[:,0]),*ci(z[:,1]-ref[:,1]),*ci(z[:,6]-ref[:,6])))
            rows.append((split,name,*ci(stats['fixed'][:,0]-z[:,0]),*ci(z[:,1]-stats['fixed'][:,1]),*ci(stats['old38'][:,0]-z[:,0]),*ci(z[:,6]-stats['old38'][:,6]),z[:,0].mean(),z[:,6].mean(),tail(ds[None])[0],z[:,4].max()))
    pd.DataFrame(rows,columns='split policy gain_fixed lo hi extra_cost cost_lo cost_hi gain_old old_lo old_hi harm_change_old harm_lo harm_hi unmet harm01 CVaR10 violations'.split()).to_csv(OUT/'replication_results.csv',index=False)
    pd.DataFrame(details,columns=['split','policy','panel']+META).to_csv(OUT/'replication_panels.csv.gz',index=False)
    pd.DataFrame(quotas,columns='split policy efficient_panels protected_panels old_panels'.split()).to_csv(OUT/'mix_actual_counts.csv',index=False)
    pd.DataFrame(vs,columns='split policy comparator gain lo hi delta_cost cost_lo cost_hi delta_harm harm_lo harm_hi'.split()).to_csv(OUT/'replication_contrasts.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['lock','run','score']);a=p.parse_args()
    if a.mode=='lock':lock()
    elif a.mode=='score':eval_all()
    else:build();eval_all()
