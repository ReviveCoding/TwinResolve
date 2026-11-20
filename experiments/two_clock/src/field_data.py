from pathlib import Path
import collections,hashlib,json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'replayed'
D.mkdir(exist_ok=True)
I=ROOT/'raw_acn'
def extract():
    meta={v['digest']:v for v in json.loads((I/'trace_sampling.json').read_text())}
    desired=json.loads((I/'trace_public_hashes.json').read_text())
    events=[];raw=[];hits=[];nfile=0
    for f in sorted((I/'traces').glob('*.gz')):
        assert hashlib.sha256(f.read_bytes()).hexdigest()==desired[f.stem]
        z=meta[f.stem];df=pd.read_csv(f)
        validp=df['Actual Pilot (A)'].between(0,80)
        validc=df['Charging Current (A)'].between(0,85)
        raw.append((z['site'],validp.any(),validc.any(),df['Actual Pilot (A)'][validp].nunique()))
        if z['site']!='caltech':continue
        mask=validp&validc
        time=pd.to_datetime(df.iloc[:,0][mask],utc=True,format='mixed').to_numpy(dtype='datetime64[ns]').astype('int64')/1e9
        pp=df['Actual Pilot (A)'].to_numpy()[mask];cc=df['Charging Current (A)'].to_numpy()[mask]
        ix=np.argsort(time,kind='stable');tt=time[ix];sel=np.r_[np.diff(tt)>0,True];pp=pp[ix][sel];cc=cc[ix][sel];tt=tt[sel];tt=tt-tt[0]
        duration=np.diff(tt)
        if len(tt)<16 or tt[-1]>6*86400:continue
        nfile+=1
        # Absolute Ah counters are built only from intervals whose endpoints precede or equal the change.
        Ah=np.r_[0,np.cumsum(np.where(duration<=24,cc[:-1]*duration/3600.,0))]
        Qh=np.r_[0,np.cumsum(np.where(duration<=24,pp[:-1]*duration/3600.,0))]
        major=np.flatnonzero(np.abs(np.diff(pp))>=2)+1
        for idx in major:
            ti=tt[idx];p0=pp[idx-1];p1=pp[idx]
            if min(p0,p1)<6 or ti<48 or tt[-1]-ti<24:continue
            prev=np.searchsorted(tt,ti+np.arange(-48,0,4),side='right')-1
            if (prev<0).any():continue
            stale=ti+np.arange(-48,0,4)-tt[prev]
            if (stale>8).any() or np.max(np.abs(pp[prev[-3:]]-p0))>1 or ti-tt[idx-1]>8:continue
            left=np.searchsorted(tt,ti-12);right=np.searchsorted(tt,ti+24,side='right')
            if (np.max(np.abs(pp[left:idx]-p0),initial=0)>1 or np.max(np.abs(pp[idx:right]-p1),initial=0)>1):continue
            tg=ti+np.array([4.,12.,24.]);b=np.searchsorted(tt,tg).clip(1,len(tt)-1);b=np.where(np.abs(tt[b]-tg)<np.abs(tt[b-1]-tg),b,b-1)
            if np.max(np.abs(tt[b]-tg))>2.5 or (np.abs(pp[b]-p1)>1).any():continue
            other=major[major<idx];steady=ti-tt[other[-1]] if len(other) else ti
            seq=np.column_stack([pp[prev],cc[prev],stale])
            static=[p0,p1,p1-p0,cc[idx-1],np.median(cc[prev[-3:]]),ti/3600.,Ah[idx],Qh[idx],min(3600.,steady)/60.,ti-tt[idx-1]]
            # Resample this same observed prefix by 32 ampere-seconds of commanded charge per index.
            elapsed_charge=Qh[:idx+1]*3600.
            levels=elapsed_charge[-1]+np.arange(-12,0)*32.
            ei=np.minimum(np.searchsorted(elapsed_charge,levels,side='right')-1,idx-1)
            ev=np.maximum(ei,0);evnext=np.minimum(ev+1,idx)
            observed=(ei>=0)&(tt[evnext]-tt[ev]<=8)&(pp[ev]>0)&(ti-tt[ev]<=600)
            extra=np.column_stack([pp[ev],cc[ev],np.minimum(64.,ti-tt[ev])/8.,observed.astype(float)])
            extra[~observed]=0.
            events.append((z['period'],z['week'],f.stem,seq,static,cc[b],extra))
        grid=np.arange(0,tt[-1],4);oi=np.searchsorted(tt,grid,side='right')-1
        good=(oi>=0)&(grid-tt[np.maximum(0,oi)]<=8)
        gp=pp[np.maximum(0,oi)];bin=np.where(good&(np.abs(gp-8)<=1.),0,np.where(good&(np.abs(gp-16)<=1.),1,-1))
        for rr in (2,3):
            def pat(a,b):return np.r_[0,np.ones(a,int),0,np.ones(b,int),0]
            if len(bin)<2*rr+3:continue
            windows=np.lib.stride_tricks.sliding_window_view(bin,2*rr+3)
            aa=np.flatnonzero(np.all(windows==pat(rr,rr),axis=1));bb=np.flatnonzero(np.all(windows==pat(rr-1,rr+1),axis=1))
            pair=any(np.any((np.abs(bb-u)*4<=1800)&(np.abs(bb-u)>=2*rr+3)) for u in aa) if len(bb) else False
            hits.append([rr,len(aa),len(bb),int(pair)])
    out={name:np.stack([r[k] for r in events]) for k,name in enumerate(('period','week','trace','seq','static','y','exposure'))}
    np.savez_compressed(D/'archive_steps.npz',**out)
    result={'all':{s:[sum(t[0]==s for t in raw),sum(t[0]==s and t[1] for t in raw),sum(t[0]==s and t[2] for t in raw),sum(t[0]==s and t[3]>1 for t in raw)] for s in ('caltech','jpl')},'matched':{str(rr):np.sum([h[1:] for h in hits if h[0]==rr],0).tolist() for rr in (2,3)}}
    for s in np.unique(out['period']):
        ix=out['period']==s;result[s]=[int(sum(ix)),len(np.unique(out['trace'][ix])),len(np.unique(out['week'][ix]))]
    print(result);(D/'archive_counts.json').write_text(json.dumps(result,indent=2,default=int))
if __name__=='__main__':extract()
