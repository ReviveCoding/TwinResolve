"""Continuous multiday replay with event-time updates. One physical energy trace has two scoring targets."""
from pathlib import Path
import numpy as np,pandas as pd,json,subprocess,ctypes as ct,sys,os,hashlib
import native as nt
R,D,O=nt.R,nt.D,nt.O
def build():
    s=(R/'src/dispatch.cpp').read_text().replace('MaxEV=18,','MaxEV=512,').replace('MaxNodes=360, MaxEdges=8192','MaxNodes=1120, MaxEdges=131072')
    s=s.replace('double pil[MaxEV][512]{},meter[MaxEV][512]{},exposure[MaxEV]{};', '''static thread_local double pil[MaxEV][8192],meter[MaxEV][8192];double exposure[MaxEV]{};
    for(int v=0;v<n;v++){std::fill(pil[v],pil[v]+last+1,0.);std::fill(meter[v],meter[v]+last+1,0.);}''')
    s=s.replace('bool event=false;for(int i=0;i<n;i++)event', 'if(t%288==0){checks=0;acts=0;} bool event=false;for(int i=0;i<n;i++)event')
    s=s.replace('t>=start_at && nj>=2','t%288>=start_at && nj>=2')
    s=s.replace('t>=512','t>=8192')
    s=s.replace('double first_features[4][79]','double report_table[512][16][3],site_sums[512][4];\ndouble first_features[4][79]')
    s=s.replace('const double*r=rows+11*i;\n                    if(t<int(r[0])','''double observable[11];std::copy(rows+11*i,rows+11*i+11,observable);
                    for(int j=0;j<16;j++){if(t<report_table[i][j][0])break;observable[2]=report_table[i][j][1];observable[4]=report_table[i][j][2];}const double*r=observable;
                    if(t<int(r[0])''')
    s=s.replace('energy[i]+=e;cost+=e*price(t)*.01;','site_sums[i][0]+=e;site_sums[i][1]+=e*price(t)*.01;site_sums[i][2]+=1;energy[i]+=e;cost+=e*price(t)*.01;')
    s+='\nextern "C" void set_reports(const double *p,int n){std::memcpy(report_table,p,n*16*3*sizeof(double));std::memset(site_sums,0,sizeof(site_sums));}\nextern "C" void get_site(double *p,int n){std::memcpy(p,site_sums,n*4*sizeof(double));}'
    path=R/'src/site.cpp';path.write_text(s);subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC','-I',str(R/'archive/src'),str(path),'-o',str(R/'src/site.tmp.so')],check=True);(R/'src/site.tmp.so').replace(R/'src/site.so')
def phmap():
    p=D/'station_phases.json'
    if p.exists():return json.loads(p.read_text())
    return {}
def design(site):
    src=pd.DataFrame(json.loads((D/('source_'+site+'.json')).read_text()))
    for c in ('connectionTime','disconnectTime'):src[c]=pd.to_datetime(src[c],utc=True,format='mixed').dt.tz_convert('America/Los_Angeles')
    src=src.sort_values('connectionTime').drop_duplicates(['stationID','connectionTime'])
    origin=pd.Timestamp('2021-09-01',tz='America/Los_Angeles');minutes=lambda t:(t-origin).total_seconds()/300
    # The official portal's requested UTC range includes brief arrivals on Aug 31 local. Exclude exposed dates.
    src=src[src.connectionTime>=origin]
    src=src[(src.disconnectTime>src.connectionTime)&(src.kWhDelivered>=0)].reset_index(drop=True)
    before=read_history(site);mh=float(before.dwell.median());mr=float(before.energy.median())
    hist_byhour=before.groupby('hour')[['dwell','energy']].median()
    # Estimate the site-specific calibration strictly within prior days.
    factor=float(np.clip(before.energy.mean()/max(.1,before.energy.median()),.85,1.15))
    maps=phmap().get(site,{})
    rows=[];updates=[];targets=[];days=[];matched=[];request_support=[];reported=[];later_updates=[]
    for i,d in src.iterrows():
        arr=int(np.floor(minutes(d.connectionTime)));dep=max(arr+1,int(np.ceil(minutes(d.disconnectTime))))
        if arr<0 or dep>=8191:raise ValueError('out of supported full replay')
        bins=hist_byhour.loc[d.connectionTime.hour] if d.connectionTime.hour in hist_byhour.index else [mh,mr];dur,req=map(float,bins)
        user=d.userInputs if isinstance(d.userInputs,list) else [];rr=[]
        for u in user:
            z=pd.to_datetime(u.get('modifiedAt'),utc=True,errors='coerce');energy=u.get('kWhRequested');duration=u.get('minutesAvailable')
            if pd.notna(z) and z<=d.disconnectTime and energy is not None and duration is not None and float(energy)>0 and float(duration)>0:rr.append((int(np.ceil(minutes(z))),max(1,float(duration)/5),float(energy)))
        rr.sort();q=rr[0] if rr else (100000,dur,req);final=rr[-1][2] if rr else np.nan
        stat=d.spaceID;has=stat in maps;phase=int(maps[stat]) if has else int.from_bytes(hashlib.sha256(stat.encode()).digest()[:4],'little')%3
        # Latent vehicle energy and acceptance are scenario inputs; reported demand is a separate evaluation endpoint.
        latency=int.from_bytes(hashlib.sha256(('lag|'+str(stat)).encode()).digest()[:4],'little')%3
        plant_demand=max(.001,d.kWhDelivered);rows.append([arr,dep,max(1,dur),plant_demand,max(.1,req),32,32,.80,latency,.35,phase]);assert len(rr)<=16;updates.append((rr+[(100000,dur,req)]*16)[:16]);targets.append([final,float(d.kWhDelivered)]);days.append(str(d.connectionTime.date()));matched.append(has);request_support.append(bool(rr));reported.append(q[0]);later_updates.append(max(0,len(rr)-1))
    return np.ascontiguousarray(rows,'d'),np.asarray(updates,'d'),np.array(targets),np.array(days),np.array(matched),factor,sum(later_updates)
def read_history(site):
    locked=D/('history_'+site.lower()+'.csv.gz')
    if locked.exists():
        z=pd.read_csv(locked);start=pd.to_datetime(z.arrival,utc=True,format='mixed');end=pd.to_datetime(z.departure,utc=True,format='mixed')
        cut=(end<pd.Timestamp('2021-09-01',tz='America/Los_Angeles'))
        return pd.DataFrame(dict(hour=start.dt.tz_convert('America/Los_Angeles').dt.hour,dwell=(end-start).dt.total_seconds()/300,energy=z['delivered_energy (kWh)']))[cut].dropna()
    # Archived SustainGym split with service and requested kWh, before the held-out month.
    import glob
    for root in (R.parent/'tr4/work/sessions',R.parent/'twinresolve_next/work',R.parent/'tr4/work/replica'):
        files=[x for x in root.rglob('*.csv*') if site.lower() in str(x).lower() and '2021-05' in str(x)]
        if files:break
    if files:
        z=pd.read_csv(files[0]);cols=list(z);a=next((c for c in cols if c.lower() in ('arrival','connectiontime')),None);e=next((c for c in cols if c.lower() in ('departure','disconnecttime')),None);en=next((c for c in cols if c.lower() in ('kwhdelivered','kwh_delivered','energy_delivered','energy_charged')),None)
        if a and e and en:
            t=pd.to_datetime(z[a],utc=True,format='mixed');fin=pd.to_datetime(z[e],utc=True,format='mixed');d=pd.DataFrame(dict(hour=t.dt.tz_convert('America/Los_Angeles').dt.hour,dwell=(fin-t).dt.total_seconds()/300,energy=z[en]));return d.dropna()
    # Same published historical record on each site for a transferable unspecialized prior.
    x=pd.read_csv(R.parent/'tr4/work/acn_raw_sessions.csv');t=pd.to_datetime(x.connectionTime,utc=True);fin=pd.to_datetime(x.disconnectTime,utc=True)
    cut=(t<pd.Timestamp('2021-09-01',tz='America/Los_Angeles'))&(fin<pd.Timestamp('2021-09-01',tz='America/Los_Angeles'));d=pd.DataFrame(dict(hour=t.dt.tz_convert('America/Los_Angeles').dt.hour,dwell=(fin-t).dt.total_seconds()/300,energy=x.kWhDelivered));return d[cut].dropna()
def run():
    q=ct.CDLL(str(R/'src/site.so'));i=ct.c_int;p=nt.fp
    q.configure.argtypes=[i,i,i,i,i,ct.c_double,ct.c_ulonglong,i];q.replay_sensitivity.argtypes=[p,i,p,i,p,i,i,i,ct.c_double,nt.ip,i];q.set_reports.argtypes=[p,i];q.get_site.argtypes=[p,i];q.load_tables.argtypes=[p]*5
    nt.load=q.load_tables;nt.tables(0);records=[];aud=[]
    for site in ('Caltech','JPL'):
        day,rep,tg,ds,known,fac,extras=design(site);n=len(day);aud.append(dict(site=site,sessions=n,reported=int(np.isfinite(tg[:,0]).sum()),days=len(np.unique(ds)),first=min(ds),last=max(ds),matched_public_phase=int(sum(known)),after_first_report_updates=extras,historical_shrinkage=fac))
        for law,m in [('legacy',0),('live4',1),('live14',2)]:
            for a,mode,p1,rule,factor in [('old4h',0,0,0,1),('tariff6h',6,0,0,1),('frozen4',0,0,2,1),('sLLFgrid',4,0,0,1),('QCfast',5,0,0,1),('P0M',6,0,0,1),('P1M',6,1,0,1),('P0T',6,0,12,1),('P1T',6,1,12,1),('FULL',7,1,18,1),('FULLsite',7,1,18,fac)]:
                data=day.copy();pars=np.array([0.,np.log(factor),0.,0.,0.]);count=4 if rule else 0;q.configure(mode,0,p1,48 if a in ('old4h','frozen4') else 72,3 if mode==0 else 1,1.,123,-1)
                # Each decision is computed once in a continuous, common facility with carry-over across midnight.
                q.set_reports(rep,n);obs=np.empty(6+n);logs=np.zeros(6,'i');q.replay_sensitivity(data,n,pars,1,obs,108,rule,count,.075 if rule==2 else 0.,logs,m)
                assert obs[4]==0;sr=np.zeros((n,4));q.get_site(sr,n)
                for date in np.unique(ds):
                    for k,key in enumerate(('declared_timestamped','delivered_proxy')):
                        mask=(ds==date)&np.isfinite(tg[:,k]);num=mask.sum()
                        if not num:continue
                        gap=np.maximum(0,tg[mask,k]-sr[mask,0]);records.append([f'T.{site}_{law}.{a}',date,key,num,gap.mean(),sr[mask,1].mean(),(gap<=.5).mean(),sr[mask,0].sum(),obs[4]])
    pd.DataFrame(records,columns='id date target n unmet cost service total_kWh issued_violations'.split()).to_csv(O/'site_days.csv.gz',index=False)
    pd.DataFrame(aud).to_csv(O/'site_support.csv',index=False)
if __name__=='__main__':build();run()
