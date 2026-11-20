from pathlib import Path
import numpy as np,pandas as pd,re,json,hashlib,multiprocessing as mp,time
R=Path(__file__).resolve().parents[1];D=R/'data'
def extract(z):
    f=D/'raw'/(z['digest']+'.gz');ev=[]
    if not f.exists():return 'unavailable',ev
    df=pd.read_csv(f)
    if not {'Actual Pilot (A)','Charging Current (A)'}.issubset(df):return 'missing_columns',ev
    ok=df['Actual Pilot (A)'].between(0,80)&df['Charging Current (A)'].between(0,85)
    if ok.sum()<16:return 'missing_channels',ev
    sub=df[ok];t=pd.to_datetime(sub.iloc[:,0],utc=True,format='mixed').astype('int64').to_numpy()/1e9
    o=np.argsort(t,kind='stable');o=o[np.r_[np.diff(t[o])>0,True]];t=t[o];t-=t[0]
    if len(t)<16 or t[-1]>6*86400:return 'invalid_span',ev
    p=sub['Actual Pilot (A)'].to_numpy()[o];c=sub['Charging Current (A)'].to_numpy()[o]
    dt=np.diff(t);ah=np.r_[0,np.cumsum(np.where(dt<=24,c[:-1]*dt/3600,0))]
    qh=np.r_[0,np.cumsum(np.where(dt<=24,p[:-1]*dt/3600,0))];major=np.flatnonzero(abs(np.diff(p))>=2)+1
    for j,idx in enumerate(major):
        ti=t[idx];p0,p1=p[idx-1:idx+1]
        if min(p0,p1)<6 or ti<48 or t[-1]-ti<24:continue
        tg0=ti+np.arange(-48,0,4);prev=np.searchsorted(t,tg0,side='right')-1;stale=tg0-t[prev]
        if (prev<0).any() or stale.max()>8 or abs(p[prev[-3:]]-p0).max()>1 or ti-t[idx-1]>8:continue
        left=np.searchsorted(t,ti-12);end=np.searchsorted(t,ti+24,side='right')
        if np.max(abs(p[left:idx]-p0),initial=0)>1 or np.max(abs(p[idx:end]-p1),initial=0)>1:continue
        tg=ti+np.array([4.,12.,24.]);b=np.searchsorted(t,tg).clip(1,len(t)-1);b=np.where(abs(t[b]-tg)<abs(t[b-1]-tg),b,b-1)
        if abs(t[b]-tg).max()>2.5 or (abs(p[b]-p1)>1).any():continue
        steady=ti-t[major[j-1]] if j else ti
        static=[p0,p1,p1-p0,c[idx-1],np.median(c[prev[-3:]]),ti/3600,ah[idx],qh[idx],min(3600,steady)/60,ti-t[idx-1]]
        hist=qh[:idx+1]*3600;ei=np.minimum(np.searchsorted(hist,hist[-1]+np.arange(-12,0)*32.,side='right')-1,idx-1);q=np.maximum(ei,0)
        obs=(ei>=0)&(t[np.minimum(q+1,idx)]-t[q]<=8)&(p[q]>0)&(ti-t[q]<=600)
        ex=np.column_stack([p[q],c[q],np.minimum(64,ti-t[q])/8,obs]);ex[~obs]=0
        edge=np.searchsorted(t,ti+300);w=np.nan;tail=np.full(3,np.nan)
        if edge<len(t) and np.max(dt[idx:edge],initial=0)<=8 and np.max(abs(p[idx:edge+1]-p1),initial=0)<=1:
            rel=np.r_[t[idx:edge]-ti,300.];meter=np.r_[c[idx:edge],np.interp(ti+300,t,c)]
            w=np.trapezoid(meter,rel)/3600
            tail=np.interp([60,120,300],rel,meter)
        ev.append((z['site'],z['week'],z['digest'],np.c_[p[prev],c[prev],stale],static,c[b],ex,w,tail,c[idx]))
    return 'usable_channels',ev
if __name__=='__main__':
    manifest=json.loads((D/'raw_selection.json').read_text())
    with mp.get_context('fork').Pool(4) as p:res=p.map(extract,manifest,chunksize=10)
    ev=[r for _,v in res for r in v]
    pd.DataFrame([dict(site=z['site'],week=z['week'],digest=z['digest'],status=s,events=len(v)) for z,(s,v) in zip(manifest,res)]).to_csv(R/'results/trace_audit.csv',index=False)
    names=('site','week','trace','seq','static','y','exposure','ah5','tail','current0')
    d={n:np.stack([row[i] for row in ev]) for i,n in enumerate(names)}
    # Chronological partition is set by sampled source weeks before assessing event yield.
    weeks=sorted({z['week'] for z in manifest if z['site']=='caltech'})
    a,b,c=(int(len(weeks)*v) for v in (.60,.75,.85));split={w:('train' if i<a else 'dev' if i<b else 'cal' if i<c else 'test') for i,w in enumerate(weeks)}
    d['role']=np.array([split[w] if s=='caltech' else 'external' for w,s in zip(d['week'],d['site'])]);np.savez_compressed(D/'field_fresh.npz',**d)
    print(pd.crosstab(d['site'],d['role']),pd.Series(d['role'][np.isfinite(d['ah5'])]).value_counts(),flush=True)
