"""Prespecified privacy utility and feasibility-driven current-only external analysis."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from real import load_sessions,as_seconds

def dp(s):
    s=s[s.uid.ne('')&s.eligible].copy()
    s['hour']=s.arr.dt.tz_convert('America/Los_Angeles').dt.hour
    s['dow']=s.arr.dt.tz_convert('America/Los_Angeles').dt.weekday
    s['cell']=(s.dow*4+s.hour//6)*4+np.digitize(s.dur,[120,240,480])
    tr=s[s.split=='train'].copy();te=s[s.split=='test']
    tr['order']=tr.sid.map(lambda v:hashlib.sha256(('dp-v1|'+v).encode()).hexdigest())
    clipped=tr.sort_values('order').groupby('uid').head(8)
    def hist(v):return np.bincount(v.cell,minlength=112)
    ht=hist(te);u=hist(tr);v=hist(clipped)
    rows=[]
    for eps in ['raw','clip',1,4,8]:
        for seed in ([17] if isinstance(eps,str) else range(32)):
            z=u if eps=='raw' else (v if eps=='clip' else np.maximum(0,v+np.random.default_rng(seed).laplace(0,8/eps,len(v))))
            p=(z+0.5)/(z.sum()+len(z)*.5);q=ht/ht.sum()
            tv=.5*abs(p-q).sum()
            rows.append([str(eps),seed,tv,-np.dot(q,np.log(p)),len(tr),len(clipped),tr.uid.nunique(),len(te)])
    pd.DataFrame(rows,columns=['privacy_setting','noise_seed','test_TV','test_cross_entropy','train_sessions','clipped_sessions','train_users','test_sessions']).to_csv('results/privacy_utility.csv',index=False)

def external(s):
    idx=pd.read_csv('evidence/sensor_index.csv');s=s.set_index('sid');records=[];counts=[]
    for row in idx[idx.status=='ok'].itertuples():
        if row.sid not in s.index:continue
        z=s.loc[row.sid];d=pd.read_csv(Path('data/traces')/row.file)
        t=as_seconds(d.iloc[:,0]);i=d['Charging Current (A)'].to_numpy(float);p=d['Actual Pilot (A)'].to_numpy(float);v=d['Voltage (V)'].to_numpy(float);e=d['Energy Delivered (kWh)'].to_numpy(float)
        counts.append([row.site,row.sid,int(np.isfinite(p).sum()),int(np.isfinite(i).sum()),int(np.isfinite(e).sum())])
        if not z.eligible or len(d)<4:continue
        st=t[0];W=int((t[-1]-st)//300)+1
        if W<3 or W>3000:continue
        # Vectorized left-continuous integration at bin boundaries; a gap over 10 min earns zero coverage.
        dt=np.diff(t);ok=(dt>0)&(dt<=600)&np.isfinite(i[:-1])&(i[:-1]>=0)
        bounds=st+np.arange(W+1)*300
        ind=np.clip(np.searchsorted(t,bounds,side='right')-1,0,len(t)-2)
        def integrate(signal,mask):
            weight=np.where(mask,signal,0.);cum=np.r_[0,np.cumsum(weight*dt)]
            return np.diff(cum[ind]+weight[ind]*np.clip(bounds-t[ind],0,dt[ind]))
        cov=integrate(np.ones(len(dt)),ok);cur=integrate(np.nan_to_num(i[:-1]),ok)/np.maximum(cov,1)
        prev=np.clip(np.searchsorted(t,bounds[:-1],side='right')-1,0,len(t)-1)
        for k in np.flatnonzero((cov>=240)&(np.r_[0,cov[:-1]]>=240)&(np.r_[0,0,cov[:-2]]>=240)):
            if k<2:continue
            start=prev[k];last=min(len(t)-1,np.searchsorted(t,bounds[k+1],side='right')-1)
            energy=e[last]-e[start] if np.isfinite(e[last]+e[start]) and e[last]>=e[start] and bounds[k+1]-t[last]<=60 else np.nan
            records.append((row.sid,z.split,row.site,str(z.week.date()),k*5,cur[k-1],cur[k-2],cur[k],cov[k],v[start],energy))
    a=pd.DataFrame(records,columns=['sid','split','site','week','elapsed','lag1','lag2','current','coverage','available_voltage','meter_kwh'])
    df=pd.DataFrame(counts,columns=['site','sid','pilots','currents','meter'])
    df.groupby('site').agg(files=('sid','size'),with_pilot=('pilots',lambda x:(x>0).sum()),with_current=('currents',lambda x:(x>0).sum()),with_meter=('meter',lambda x:(x>0).sum())).to_csv('results/channel_availability.csv')
    tr=a.split=='train';cols=['elapsed','lag1','lag2']
    model=HistGradientBoostingRegressor(loss='absolute_error',max_iter=70,max_leaf_nodes=15,early_stopping=False,random_state=17)
    model.fit(a.loc[tr,cols],(a.current-a.lag1)[tr])
    rows=[]
    for name,y in [('persistence',a.lag1.to_numpy()),('residual_gbdt',np.clip(a.lag1.to_numpy()+model.predict(a[cols]),0,80))]:
        temp=a.copy();temp['ae']=abs(y-a.current);temp['signed_energy']=y*a.available_voltage*a.coverage/3.6e6-a.meter_kwh
        for label,mask in [('caltech',a.split=='test'),('jpl',a.split=='external')]:
            g=temp[mask]
            if not len(g):continue
            se=g.dropna(subset=['signed_energy']).groupby('sid').signed_energy.agg(['sum','size'])
            se=se[se['size']>=3]
            rows.append([name,label,len(g),g.sid.nunique(),g.ae.mean(),g.groupby('sid').ae.mean().mean(),len(se),se['sum'].abs().mean() if len(se) else np.nan])
    pd.DataFrame(rows,columns=['model','site','windows','sessions','current_mae_A','session_macro_mae_A','sessions_with_meter','covered_windows_energy_mae_kwh_per_session']).to_csv('results/current_only_transfer.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=2):
        s=load_sessions();dp(s);external(s);print('current-only and privacy studies complete',flush=True)
