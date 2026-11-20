"""Retrieve pinned public ACN archives. Run from the experiment directory."""
import ast
import concurrent.futures
import csv
import gzip
import hashlib
import io
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

RAW = ('M-Chandana/EV-Charging-Demand-Analytics','2752a681b8a8ec6f7721417ca4c7d6162e025a6b')
SESSION = ('chrisyeh96/sustaingym','eac2a4d5ce4ccf44b13c290edac72532c68e30f5')
SENSOR = ('tongxin-li/ACN-Data-Static','abb7cf15cc7108913e965d4375cc7270d532b65f')
PERIODS = ['2019-05-01 2019-08-31','2019-09-01 2019-12-31','2020-02-01 2020-05-31','2021-05-01 2021-08-31']
START,END = '2018-05-01','2020-06-01'

def h(x): return hashlib.sha256(str(x).encode()).hexdigest()
def pull(repo, path):
    url='https://raw.githubusercontent.com/'+repo[0]+'/'+repo[1]+'/'+quote(path)
    for retry in range(3):
        try:
            with urlopen(Request(url,headers={'User-Agent':'TwinResolve-research-data/1'}),timeout=22) as resp:
                return resp.read()
        except Exception as e:
            if getattr(e,'code',None)==404 or retry==2: raise
            time.sleep(1+retry)

def read_inputs(value):
    if pd.isna(value) or not str(value).strip(): return []
    for parser in (json.loads,ast.literal_eval):
        try:
            items=parser(value);return items if isinstance(items,list) else []
        except (TypeError,ValueError,SyntaxError): pass
    return []

def session_table():
    p=Path('data/raw_sessions.csv')
    if not p.exists(): p.write_bytes(pull(RAW,'acn_raw_sessions.csv'))
    b=p.read_bytes()
    assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()=='f00ca261f8f2de14d6797db0ce2e23ad2f691fec'
    raw=pd.read_csv(p,dtype={'userID':'string','siteID':'string'})
    ac=raw[raw.siteID.astype(str).isin(['2','0002'])].copy()
    if ac.empty: raise ValueError('Caltech site missing '+str(raw.siteID.value_counts().to_dict()))
    frames=[]
    a=pd.DataFrame({'sid':ac.sessionID,'site':'caltech','arr':pd.to_datetime(ac.connectionTime,utc=True,format='mixed'),'dep':pd.to_datetime(ac.disconnectTime,utc=True,format='mixed'),'kwh':pd.to_numeric(ac.kWhDelivered,errors='coerce'),'station':ac.stationID.astype(str),'uid':ac.userID.map(lambda u:h('acn-user|'+str(u)) if pd.notna(u) else ''),'requested':np.nan,'reported_dep':pd.NaT})
    requests={}
    for row in ac.itertuples():
        z=read_inputs(row.userInputs)
        if z: requests[str(row.sessionID)]=z
    evidence=[]
    for sid,items in requests.items():
        for x in items:
            if isinstance(x,dict) and x.get('modifiedAt'):
                m=pd.to_datetime(x['modifiedAt'],utc=True,errors='coerce')
                d=pd.to_datetime(x.get('requestedDeparture'),utc=True,errors='coerce')
                try: e=float(x.get('kWhRequested',np.nan))
                except (ValueError,TypeError): e=np.nan
                if pd.notna(m): evidence.append((sid,m,d,e))
    pd.DataFrame(evidence,columns=['sid','modified','reported_dep','requested']).to_csv('data/requests.csv.gz',index=False)
    frames.append(a)
    external=[]
    for period in PERIODS:
        rawpath='sustaingym/data/evcharging/acn_data/jpl/'+period+'.csv.gz'
        p=Path('data')/('jpl_'+period.replace(' ','_')+'.csv.gz')
        if not p.exists(): p.write_bytes(pull(SESSION,rawpath))
        x=pd.read_csv(p);external.append(x)
    j=pd.concat(external,ignore_index=True)
    frames.append(pd.DataFrame({'sid':j.session_id,'site':'jpl','arr':pd.to_datetime(j.arrival,utc=True,format='mixed'),'dep':pd.to_datetime(j.departure,utc=True,format='mixed'),'kwh':pd.to_numeric(j['delivered_energy (kWh)'],errors='coerce'),'station':j.station_id,'uid':'','requested':np.nan,'reported_dep':pd.NaT}))
    all_s=pd.concat(frames,ignore_index=True).drop_duplicates('sid')
    all_s['local']=all_s.arr.dt.tz_convert('America/Los_Angeles').dt.tz_localize(None)
    all_s['week']=all_s.local.dt.to_period('W-SUN').apply(lambda x:str(x.start_time.date()))
    all_s['dur']=(all_s.dep-all_s.arr).dt.total_seconds()/60
    valid=all_s[(all_s.local>=START)&(all_s.local<END)&(all_s.dur>0)&(all_s.kwh>=0)].copy()
    valid.to_csv('data/sessions.csv.gz',index=False)
    print('sessions',valid.groupby('site').size().to_dict(),'unique caltech users',valid.loc[valid.uid.ne(''),'uid'].nunique(),'input records',len(evidence),flush=True)
    return valid

def get_trace(rec):
    site,sid=rec
    name=sid.replace('_','-').replace(' ','T').replace(':','-').replace('.','-')+'.csv.gz'
    garage='California_Garage_01' if site=='caltech' else 'Arroyo_Garage_01'
    path=f'time series data/{site}/{garage}/{name}'
    dest=Path('data/traces')/(site+'__'+name)
    try:
        if not dest.exists(): dest.write_bytes(pull(SENSOR,path))
        b=dest.read_bytes()
        df=pd.read_csv(io.BytesIO(b),compression='gzip',nrows=1)
        if not {'Charging Current (A)','Actual Pilot (A)'}.issubset(df): raise ValueError('sensor schema')
        return [site,sid,path,dest.name,len(b),hashlib.sha256(b).hexdigest(),'ok']
    except Exception as e:
        return [site,sid,path,dest.name,0,'',str(e)[:120]]

def main():
    for d in ['data','data/traces','evidence','results','cache']:Path(d).mkdir(exist_ok=True,parents=True)
    s=session_table();s['sample']=s.sid.map(lambda x:h('sensor-fixed-v1|'+x))
    sampled=s.sort_values('sample').groupby(['site','week']).head(8).sort_values(['site','week','sample'])
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        with open('evidence/sensor_index.csv.tmp','w',newline='',encoding='utf8') as f:
            writer=csv.writer(f);writer.writerow(['site','sid','path','file','bytes','sha256','status'])
            for i,row in enumerate(pool.map(get_trace, sampled[['site','sid']].itertuples(index=False,name=None))):
                writer.writerow(row)
                if (i+1)%100==0: f.flush();print('trace',i+1,'/',len(sampled),flush=True)
    Path('evidence/sensor_index.csv.tmp').replace('evidence/sensor_index.csv')
    idx=pd.read_csv('evidence/sensor_index.csv')
    print(idx.groupby(['site','status']).size().to_string(),flush=True)

if __name__=='__main__':main()
