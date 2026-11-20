"""Component accountability. Future-aware controls are restricted to diagnostics."""
import json,time
import numpy as np
import pandas as pd
import joblib
from scipy.stats import spearmanr
from policies import WORK,OUT,ROOT,FIX,MENUS,flatstate,query_features,queries,re_scores,ids_for,read,old_query,outcome
from evaluate4 import ci,weights
def analyze(split,m):
    d=read(split,['x','y']);x=d['x'];y=d['y'];n=len(x);rg=np.arange(n)[:,None];cs=np.arange(8);qmap=queries(m,x)
    s=flatstate(x);b=m['model'].predict(s);a=b.argmax(-1).reshape(n,8,3);acts=np.take_along_axis(y[...,0],a[...,None],axis=-1)[...,0]
    # True relative value of the query when downstream actions use the same prefit ranker.
    gain=acts[...,:1]-acts[...,1:];pred=m['query'].predict(query_features(x)).reshape(n,8,2)
    records=[]
    for idx,v in enumerate(('H','P')):
        qv=qmap['valueHP']==idx+1
        z=gain[...,idx]
        records.append((split,v,*ci(z.mean(1)),pred[...,idx].mean(),spearmanr(pred[...,idx].ravel(),z.ravel()).statistic,int(qv.sum()),z[qv].mean() if qv.any() else np.nan))
    comp=[]
    actual=lambda q:np.take_along_axis(acts,q[...,None],axis=-1)[...,0].mean(1)
    nq=np.zeros((n,8),int);none=actual(nq)
    for tag,q in qmap.items():
        v=actual(q);rnd=np.mean([actual(np.roll(q,i,axis=1)) for i in range(8)],axis=0)
        comp.append((split,tag,'vs_no_query',*ci(none-v)))
        comp.append((split,tag,'vs_random_position',*ci(rnd-v)))
    for name,mx,views in [('H_only',gain[...,0],np.ones((n,8),int)),('H_or_P',gain.max(-1),gain.argmax(-1)+1)]:
        idx=np.argsort(-mx,axis=-1)[:,:4];q=np.zeros((n,8),int);np.put_along_axis(q,idx,np.take_along_axis(views,idx,axis=1),axis=1)
        comp.append((split,name,'hindsight_vs_valueHP',*ci(actual(qmap['valueHP'])-actual(q))))
    pd.DataFrame(records,columns='split view mean_realized lo hi mean_predicted spearman case_queries realized_selected'.split()).to_csv(OUT/(split+'_query_value.csv'),index=False)
    pd.DataFrame(comp,columns='split query comparison gain lo hi'.split()).to_csv(OUT/(split+'_query_diagnostics.csv'),index=False)
    with np.load(WORK/(split+'_decisions.npz')) as Z:
        r=[]
        for qname in ('dispH','valueHP'):
            q=qmap[qname];cell_y=y[rg,cs,q,:,0];state=b.reshape(n,8,3,38)[rg,cs,q]
            raw_actions=Z['38|'+qname+'|raw|0'][0,1];u0=np.take_along_axis(cell_y,raw_actions[...,None],axis=-1)[...,0]
            for k in [1,3,5]:
                ids,mask=ids_for(state.reshape(-1,38),38,k);ids=ids.reshape(n,8,-1);mask=mask.reshape(n,8,-1);tar=np.where(mask,np.take_along_axis(cell_y,ids,axis=2),np.inf)
                best=tar.min(-1);true=cell_y.min(-1);a=Z['38|'+qname+'|k'+str(k)+'|0'][0,1];u=np.take_along_axis(cell_y,a[...,None],axis=-1)[...,0]
                flip=a!=raw_actions
                r.append((split,qname,k,flip.mean(),float(((u<u0-1e-8)&flip).sum()/max(1,flip.sum())),np.mean(best<=true+1e-8),*ci((u0-u).mean(1)),*ci((u-best).mean(1)),*ci((best-true).mean(1))))
        old=Z['old38'];new=Z['old26']
        uv=lambda sel:np.mean([outcome(y,q,a)[:,:,0].mean(1) for q,a in sel],axis=0)
        v=uv(new)-uv(old);upper=np.quantile(weights(n)@v,.95)
        pd.DataFrame([(split,*ci(v),upper,upper<.002)],columns='split lost_kwh lo hi upper95 pass_margin'.split()).to_csv(OUT/(split+'_old26_noninferiority.csv'),index=False)
    pd.DataFrame(r,columns='split query k switch_rate switch_win_rate best38_in_shortlist realized_vs_raw lo hi remaining_within lo_within hi_within outside_shortlist lo_outside hi_outside'.split()).to_csv(OUT/(split+'_shortlists.csv'),index=False)
def timings(m):
    x=read('dev',['x'])['x'][:16];s=flatstate(x);rows=[]
    for rep in range(7):
        for menu in ((38,26) if rep%2 else (26,38)):
            a=time.process_time();b=m['model'].predict(s);ids,mask=ids_for(b,menu,5);u=time.process_time()
            score=re_scores(m['pairs']['weighted'],s,b,ids,mask);result=ids[np.arange(len(s)),score.argmax(-1)];v=time.process_time();assert set(result)<=set(MENUS[menu])
            rows.append((rep,menu,len(s),(u-a)*1000,(v-u)*1000,(v-a)*1000))
    pd.DataFrame(rows,columns='rep menu states first_and_nominate_ms rerank_ms inference_ms'.split()).to_csv(OUT/'inference_timing.csv',index=False)
if __name__=='__main__':
    m=joblib.load(WORK/'models.joblib')
    for split in ('test','stress'):analyze(split,m)
    timings(m)
