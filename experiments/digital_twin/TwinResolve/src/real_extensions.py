"""Time-zero distribution forecasts, observed channel audit and paired real-cohort uncertainty."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from real import load_sessions


def observed(s):
    b = pd.read_pickle('cache/behavior.pkl')
    feat = ['sin','cos','dow','elapsed','history','prior_minutes','prior_kwh','declared_remaining','declared_kwh']
    pop = ['sin','cos','dow','elapsed','declared_remaining','declared_kwh']
    x = b[feat].fillna(-999)
    tr, ca = b.split.eq('train'), b.split.eq('cal')
    scores = {}
    for name, cols in [('hierarchical', feat), ('population', pop)]:
        m = HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=15,l2_regularization=3,early_stopping=False,random_state=17)
        m.fit(x.loc[tr,cols],b.loc[tr,'y'])
        q = m.predict_proba(x[cols])[:,1]
        ll = np.log(np.clip(q,1e-6,1-1e-6)/np.clip(1-q,1e-6,1))
        cal = LogisticRegression(C=50,max_iter=100).fit(ll[ca,None],b.loc[ca,'y'])
        scores[name] = (cal.predict_proba(ll[:,None])[:,1]-b.y.to_numpy())**2
    b['paired'] = scores['population'] - scores['hierarchical']
    effects=[]
    for name,mask,key in [('caltech',b.split.eq('test'),'week'),('known',b.split.eq('test')&b.cohort.eq('known'),'cluster'),
                          ('new_first',b.split.eq('test')&b.cohort.eq('new_first'),'cluster'),
                          ('anonymous',b.split.eq('test')&b.cohort.eq('anonymous'),'week'),
                          ('jpl',b.split.eq('external'),'week')]:
        g=b.loc[mask].groupby(key).paired.agg(['sum','size'])
        rng=np.random.default_rng(291)
        sample=rng.integers(len(g),size=(2000,len(g)))
        effect=g['sum'].to_numpy()[sample].sum(1)/g['size'].to_numpy()[sample].sum(1)
        effects.append([name,key,len(g),int(g['size'].sum()),b.loc[mask,'paired'].mean(),*np.quantile(effect,[.025,.975])])
    pd.DataFrame(effects,columns=['cohort','cluster_unit','n_clusters','decision_count','brier_gain_pop_minus_hier','ci_low','ci_high']).to_csv('results/observed_cluster_ci.csv',index=False)
    q=pd.read_csv('data/requests.csv.gz')
    q['modified']=pd.to_datetime(q.modified,utc=True,format='mixed',errors='coerce')
    q['requested']=pd.to_numeric(q.requested,errors='coerce')
    base=s[['sid','site','arr','dep','split','eligible','uid']]
    joined=q.merge(base,on='sid')
    q_valid=joined.modified.notna()&joined.requested.gt(0)
    terminal=joined[q_valid & joined.modified.le(joined.dep) & joined.modified.ge(joined.arr)].groupby('sid').size()
    immediate=joined[q_valid & joined.modified.le(joined.arr+pd.Timedelta(minutes=15)) & joined.modified.ge(joined.arr)].sort_values('modified').drop_duplicates('sid',keep='last').set_index('sid').requested
    first=b.loc[b.elapsed.eq(0)].copy()
    first['request_15min']=first.sid.map(immediate)
    credit=s.copy()
    credit['report_by_departure']=credit.sid.isin(terminal.index)
    credit['report_15min']=credit.sid.isin(immediate.index)
    credit['identified']=credit.uid.ne('')
    credit.groupby(['site','split','eligible']).agg(sessions=('sid','size'),identified=('identified','sum'),positive_report_15min=('report_15min','sum'),positive_report_by_departure=('report_by_departure','sum')).to_csv('results/report_availability.csv')
    pre=['sin','cos','dow','history','prior_minutes','prior_kwh']
    outputs=[]
    for label in ['remaining','request_15min']:
        a=first[first[label].notna()].copy()
        tr=a.split.eq('train')
        if not tr.any(): continue
        predictions=[]
        for quant in [.1,.5,.9]:
            mod=HistGradientBoostingRegressor(loss='quantile',quantile=quant,max_iter=75,max_leaf_nodes=12,l2_regularization=3,early_stopping=False,random_state=17)
            mod.fit(a.loc[tr,pre],a.loc[tr,label]);predictions.append(mod.predict(a[pre]))
        pop=np.tile(np.quantile(a.loc[tr,label],[.1,.5,.9]),(len(a),1))
        for model,qv in [('train_marginal',pop),('gbdt',np.sort(np.stack(predictions,axis=1),axis=1))]:
            for site,mask in [('caltech',a.split.eq('test')),('jpl',a.split.eq('external'))]:
                if not mask.any():continue
                ys=a.loc[mask,label].to_numpy();qs=qv[mask]
                outputs.append([label,model,site,tr.sum(),len(ys),np.abs(qs[:,1]-ys).mean(),
                               np.mean((qs[:,0]<=ys)&(ys<=qs[:,2])),np.mean(qs[:,2]-qs[:,0])])
    pd.DataFrame(outputs,columns=['label','model','site','train_sessions','test_sessions','mae','coverage80','mean_width']).to_csv('results/arrival_forecasts.csv',index=False)


if __name__=='__main__':
    with threadpool_limits(limits=2):
        observed(load_sessions())
