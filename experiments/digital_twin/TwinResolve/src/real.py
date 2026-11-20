"""Chronological observed-data backtest. Only source-published features as of t."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

def dump(name,obj):
    Path('results',name).write_text(json.dumps(obj,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else str(v)),encoding='utf8')

def load_sessions():
    s=pd.read_csv('data/sessions.csv.gz',dtype={'uid':str}).fillna({'uid':''})
    for col in ('arr','dep'):s[col]=pd.to_datetime(s[col],utc=True,format='mixed')
    s['week']=pd.to_datetime(s.week)
    weeks=sorted(s.loc[s.site.eq('caltech'),'week'].unique())
    left=pd.Timestamp('2018-05-07');right=pd.Timestamp('2020-06-01')
    weeks=[w for w in weeks if left<=w<right]
    edges=[weeks[int(len(weeks)*x)] for x in (.60,.75,.85)]
    s['split']=np.select([s.week<edges[0],s.week<edges[1],s.week<edges[2]],['train','dev','cal'],default='test')
    s=s[(s.week>=left)&(s.week<right)].copy()
    flags=np.zeros(len(s),bool)
    for edge in [*edges,right]:
        b=pd.Timestamp(edge).tz_localize('America/Los_Angeles').tz_convert('UTC')
        flags|=((s.arr<b)&(s.dep>=b)).to_numpy()
    s=s[~flags].copy()
    s.loc[s.site.eq('jpl'),'split']='external'
    s['reserved']=s.uid.map(lambda u:bool(u) and int(u[:12],16)%5==0)
    trained=set(s.loc[s.split.eq('train')&(~s.reserved)&s.uid.ne(''),'uid'])
    s['cohort']=np.where(s.site.eq('jpl'),'JPL',np.where(s.uid.eq(''),'anonymous',np.where(s.uid.isin(trained),'known','new')))
    s=s.sort_values('arr').reset_index(drop=True)
    s['coldfirst']=False
    first=s[(s.split=='test')&(s.cohort=='new')].drop_duplicates('uid',keep='first').index
    s.loc[first,'coldfirst']=True
    s['group']=np.where(s.coldfirst,'new_first',np.where(s.cohort=='new','new_followup',s.cohort))
    s['eligible']=~((s.site=='caltech')&s.reserved&(s.split!='test'))
    dump('cohort.json',{'week_edges':[str(pd.Timestamp(x).date()) for x in [left,*edges,right]],'excluded_cross_boundary':int(flags.sum()),'breakdown':s.groupby(['site','split','group','eligible']).size().rename('sessions').reset_index().to_dict('records')})
    return s

def as_seconds(x):return pd.to_datetime(x,utc=True,format='mixed').astype('int64').to_numpy()/1e9 if str(pd.to_datetime(x,utc=True,format='mixed').dtype).find('[ns')>=0 else np.array([pd.Timestamp(v).timestamp() for v in x])

def behavior(s):
    inputs=pd.read_csv('data/requests.csv.gz',dtype={'sid':str})
    inputs['modified']=pd.to_datetime(inputs.modified,utc=True,format='mixed',errors='coerce')
    inputs['reported_dep']=pd.to_datetime(inputs.reported_dep,utc=True,format='mixed',errors='coerce')
    timeline={}
    for sid,g in inputs.sort_values('modified').dropna(subset=['modified']).groupby('sid',sort=False):
        timeline[sid]=(as_seconds(g.modified),np.array([t.timestamp() if pd.notna(t) else np.nan for t in g.reported_dep]),g.requested.to_numpy(float))
    history={}
    for uid,g in s[s.uid.ne('')&s.eligible].groupby('uid'):
        g=g.sort_values('dep'); history[uid]=(as_seconds(g.dep),g.dur.to_numpy(),g.kwh.to_numpy())
    rows=[];sampler=[]
    for z in s[s.eligible].itertuples():
        t0=z.arr.timestamp();dt=z.arr.tz_convert('America/Los_Angeles');hr=dt.hour+dt.minute/60
        if z.uid and not z.coldfirst and z.uid in history:
            end,pdur,peng=history[z.uid];n=np.searchsorted(end,t0,side='left');pdur=pdur[:n];peng=peng[:n]
        else: pdur=np.empty(0);peng=np.empty(0)
        upd=timeline.get(z.sid)
        if z.split=='train' and z.site=='caltech' and upd is not None:
            j=np.searchsorted(upd[0],t0+15*60,side='right')-1
            if j>=0 and np.isfinite(upd[2][j]) and 0<upd[2][j]<=75 and 30<=z.dur<=960:
                sampler.append((hr,dt.weekday(),z.dur,upd[2][j],z.kwh))
        for lag in (0,60,120,240,360,480):
            if z.dur<=lag:continue
            t=t0+lag*60;rd=rq=np.nan
            if upd is not None:
                j=np.searchsorted(upd[0],t,side='right')-1
                if j>=0:rd=(upd[1][j]-t)/60;rq=upd[2][j]
            rs=pdur[pdur>lag]
            rows.append((z.sid,z.split,z.group,z.uid if z.uid else str(z.week.date()),z.site,str(z.week.date()),np.sin(hr*np.pi/12),np.cos(hr*np.pi/12),dt.weekday(),lag,np.log1p(len(pdur)),np.mean(pdur[-8:]) if len(pdur) else np.nan,np.mean(peng[-8:]) if len(peng) else np.nan,rd,rq,len(rs),np.sum(rs<=lag+60),int(z.dur<=lag+60),z.dur-lag))
    cols=['sid','split','cohort','cluster','site','week','sin','cos','dow','elapsed','history','prior_minutes','prior_kwh','declared_remaining','declared_kwh','at_risk','exits','y','remaining']
    b=pd.DataFrame(rows,columns=cols);b.to_pickle('cache/behavior.pkl')
    sam=pd.DataFrame(sampler,columns=['hour','weekday','stay_min','request_kwh','delivered_kwh'])
    sam.to_csv('cache/training_sampler.csv.gz',index=False)
    sample=sam.sample(min(512,len(sam)),random_state=981).round(3)
    # Local cross-device input for the simulator, no session or user identifiers.
    sample.to_csv('evidence/simulation_calibration.csv',index=False)
    feats=cols[6:15];X=b[feats].copy();X=X.fillna(-999)
    tr=b.split.eq('train');ca=b.split.eq('cal'); yy=b.y.to_numpy()
    base=make_pipeline(StandardScaler(),LogisticRegression(max_iter=250))
    base.fit(X.loc[tr,['sin','cos','dow','elapsed']],yy[tr])
    p0=base.predict_proba(X[['sin','cos','dow','elapsed']])[:,1]
    pr=(b.exits.to_numpy()+8*p0)/(b.at_risk.to_numpy()+8)
    pi=(b.exits.to_numpy()+1)/(b.at_risk.to_numpy()+2)
    out=[];preds={}
    for name,cols_use in [('population_gbdt',['sin','cos','dow','elapsed','declared_remaining','declared_kwh']),('hierarchical_gbdt',feats)]:
        m=HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=15,l2_regularization=3,early_stopping=False,random_state=17)
        m.fit(X.loc[tr,cols_use],yy[tr]);prob=m.predict_proba(X[cols_use])[:,1]
        ll=np.log(np.clip(prob,1e-6,1-1e-6)/np.clip(1-prob,1e-6,1))
        calibrator=LogisticRegression(C=50,max_iter=100).fit(ll[ca,None],yy[ca])
        preds[name]=calibrator.predict_proba(ll[:,None])[:,1]
    preds.update({'population_logit':p0,'individual_only':pi,'partial_pooling':pr})
    for key,p in preds.items():
        for group,mask in [('caltech_all',b.split.eq('test')),('known',b.split.eq('test')&b.cohort.eq('known')),('new_first',b.split.eq('test')&b.cohort.eq('new_first')),('anonymous',b.split.eq('test')&b.cohort.eq('anonymous')),('jpl',b.split.eq('external'))]:
            if not mask.any():continue
            q=np.clip(p[mask],1e-6,1-1e-6); y=yy[mask];errors=(q-y)**2
            g=b.loc[mask,['cluster','week','sid']].copy();g['error']=errors
            person_score=g.groupby('cluster').error.mean().mean() if group in ('known','new_first') else np.nan
            out.append([key,group,len(g),g.sid.nunique(),brier_score_loss(y,q),log_loss(y,q,labels=[0,1]),person_score,float(y.mean())])
    pd.DataFrame(out,columns=['model','cohort','decisions','sessions','brier','binary_nll','user_macro_brier','event_rate']).to_csv('results/real_behavior.csv',index=False)
    for key in ('hierarchical_gbdt','population_gbdt','partial_pooling','population_logit'):b[key]=preds[key]
    b[b.split.isin(['test','external'])].groupby(['site','week']).apply(lambda g:pd.Series({'n':len(g),'brier_h_minus_pop':np.mean((g.hierarchical_gbdt-g.y)**2-(g.population_logit-g.y)**2)}),include_groups=False).reset_index().to_csv('evidence/behavior_week_effects.csv',index=False) if int(pd.__version__.split('.')[0])>=3 else weekly(b)
    print('behavior',len(b),'training session triplets',len(sam),flush=True)

def weekly(b):
    a=b[b.split.isin(['test','external'])].copy()
    a['brier_h_minus_pop']=(a.hierarchical_gbdt-a.y)**2-(a.population_logit-a.y)**2
    a.groupby(['site','week']).brier_h_minus_pop.agg(['mean','size']).to_csv('evidence/behavior_week_effects.csv')

def sensor_rows(s):
    s=s.set_index('sid')
    idx=pd.read_csv('evidence/sensor_index.csv')
    records=[]
    for row in idx[idx.status.eq('ok')].itertuples():
        z=s.loc[row.sid] if row.sid in s.index else None
        if z is None or not z.eligible: continue
        d=pd.read_csv(Path('data/traces')/row.file)
        timecol=d.columns[0];tt=as_seconds(d[timecol])
        d=d.rename(columns={'Actual Pilot (A)':'p','Charging Current (A)':'i','Voltage (V)':'v','Energy Delivered (kWh)':'e'})
        if len(d)<3:continue
        # Each measurement is valid until next observation, capped at ten minutes.
        valid=np.flatnonzero(np.r_[np.diff(tt)>0,False]); tt0=tt[valid];tts=tt[valid+1]
        pil=d.p.to_numpy()[valid];cur=d.i.to_numpy()[valid];en=d.e.to_numpy()[valid]
        a=tt0-tt0[0];width=len(np.arange(0,max(a[-1],0)+301,300))
        if width<3 or width>3000:continue
        windows=np.zeros((width,4));lastenergy=np.full(width,np.nan)
        for t,end,p,i,e in zip(a,tts-tt0[0],pil,cur,en):
            if end-t>600 or not np.isfinite(p+i) or p<0 or i<0:continue
            start=int(t//300);endbin=min(width-1,int((end-1e-6)//300))
            for k in range(start,endbin+1):
                length=min(end,(k+1)*300)-max(t,k*300)
                if length>0:windows[k]+=[length,length*p,length*i, length*(p-i)]
            if np.isfinite(e):lastenergy[start]=e
        good=windows[:,0]>=240
        ps=np.divide(windows[:,1],windows[:,0],out=np.zeros(width),where=good)
        cs=np.divide(windows[:,2],windows[:,0],out=np.zeros(width),where=good)
        for k in range(2,width):
            if not good[k-2:k+1].all():continue
            # Current-bin pilot is the logged control for the physical replay, prior current only.
            records.append((row.sid,z.split,z.site,str(z.week.date()),ps[k],cs[k-1],cs[k-2],ps[k-1],k*5,lastenergy[k-1],cs[k]))
    a=pd.DataFrame(records,columns=['sid','split','site','week','pilot','lag1','lag2','oldpilot','elapsed','prior_kwh','target'])
    a.to_pickle('cache/sensor.pkl');return a

def physics(s):
    a=sensor_rows(s); cols=['pilot','lag1','lag2','oldpilot','elapsed','prior_kwh'];x=a[cols].fillna(-1)
    tr=a.split.eq('train');y=a.target.to_numpy();ca=a.split.eq('cal')
    rng=np.random.default_rng(17);ii=np.flatnonzero(tr)
    if len(ii)>85000:ii=rng.choice(ii,85000,replace=False)
    models={}
    for q in (.1,.5,.9):
        m=HistGradientBoostingRegressor(loss='quantile',quantile=q,max_iter=65,max_leaf_nodes=15,early_stopping=False,random_state=17)
        m.fit(x.iloc[ii],y[ii]);models[q]=m.predict(x)
    tri=np.sort(np.stack([models[q] for q in (.1,.5,.9)],axis=1),axis=1)
    offsets=np.maximum(tri[ca,0]-y[ca],y[ca]-tri[ca,2]);adj=max(0,np.quantile(offsets,.8)) if ca.any() else 0
    cap=np.quantile(y[tr],.99);maxi=np.maximum(a.pilot.to_numpy(),0)
    pp=np.clip(tri[:,1],0,maxi); interval=np.stack([np.clip(tri[:,0]-adj,0,maxi),np.clip(tri[:,2]+adj,0,maxi)],axis=1)
    floor=np.maximum(0,a.lag1.to_numpy()); taper=np.clip(floor*np.minimum(1,(floor+.3)/np.maximum(.5,a.lag2.to_numpy())),0,maxi)
    out=[]
    for key,p in [('logged_pilot',maxi),('previous_current',a.lag1.to_numpy()),('capped_persistence',np.minimum(floor,maxi)),('taper_extrapolation',taper),('quantile_gbdt',pp)]:
        for site,mask in [('caltech',a.split=='test'),('jpl',a.split=='external')]:
            if not mask.any():continue
            dd=a[mask].copy(); err=np.abs(p[mask]-y[mask]);dd['ae']=err
            interval_cov=np.mean((y[mask]>=interval[mask,0])&(y[mask]<=interval[mask,1])) if key=='quantile_gbdt' else np.nan
            width=np.mean(interval[mask,1]-interval[mask,0]) if key=='quantile_gbdt' else np.nan
            out.append([key,site,mask.sum(),dd.sid.nunique(),err.mean(),dd.groupby('sid').ae.mean().mean(),interval_cov,width])
    pd.DataFrame(out,columns=['model','site','windows','sessions','current_mae_A','session_macro_mae_A','coverage80','width_A']).to_csv('results/real_physics.csv',index=False)
    dump('sensor_counts.json',{'source_attempts':len(pd.read_csv('evidence/sensor_index.csv')),'by_split':a.groupby(['site','split']).agg(windows=('target','size'),sessions=('sid','nunique')).reset_index().to_dict('records')})
    print('physics windows',len(a),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['behavior','physics']);args=parser.parse_args()
    with threadpool_limits(limits=3):
        ss=load_sessions();behavior(ss) if args.mode=='behavior' else physics(ss)
