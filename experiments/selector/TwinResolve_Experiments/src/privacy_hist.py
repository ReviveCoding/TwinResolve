"""Private user-level contribution limiting; public releases contain only aggregate diagnostics."""
from pathlib import Path
import sys,hashlib,urllib.request,json
import numpy as np
import pandas as pd
work,out=map(Path,sys.argv[1:3]);url='https://raw.githubusercontent.com/M-Chandana/EV-Charging-Demand-Analytics/2752a681b8a8ec6f7721417ca4c7d6162e025a6b/acn_raw_sessions.csv'
p=work/'acn_raw_sessions.csv'
if not p.exists():
 with urllib.request.urlopen(url,timeout=70) as f:p.write_bytes(f.read())
b=p.read_bytes();assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()=='f00ca261f8f2de14d6797db0ce2e23ad2f691fec'
s=pd.read_csv(p,usecols=['userID','connectionTime','disconnectTime','siteID'],dtype={'userID':'string'})
s=s[s.userID.notna() & (pd.to_numeric(s.siteID,errors='coerce')==2)].copy()
st=pd.to_datetime(s.connectionTime,utc=True,format='mixed').dt.tz_convert('America/Los_Angeles');en=pd.to_datetime(s.disconnectTime,utc=True,format='mixed')
minutes=(en-st).dt.total_seconds()/60
s['cell']=(st.dt.dayofweek*16+(st.dt.hour//6)*4+np.digitize(minutes,[120,240,480]));s['start']=st
tr=s[(st>='2018-05-07')&(st<'2019-07-29')&minutes.gt(0)].sort_values('start');te=s[(st>='2020-02-03')&(st<'2020-06-01')&minutes.gt(0)]
def vec(z):return np.bincount(z.cell,minlength=112).astype(float)
def tv(x,y):
 return np.sum(abs(x/x.sum()-y/y.sum()))/2
hold=vec(te);rows=[]
for cap in [2,4,8,16]:
 h=vec(tr.groupby('userID').head(cap))
 for eps in [.5,1,4,8,16]:
    vals=[tv(np.maximum(h+np.random.default_rng([818,cap,k]).laplace(0,cap/eps,len(h)),0),hold) for k in range(32)]
    rows.append((cap,eps,tr.userID.nunique(),len(tr),len(te),h.sum(),tv(vec(tr),hold),tv(h,hold),np.mean(vals),np.std(vals),cap/eps))
pd.DataFrame(rows,columns='cap epsilon users train_sessions future_sessions retained raw_TV clipped_TV noisy_TV noisy_SD laplace_scale'.split()).to_csv(out/'privacy_utility.csv',index=False)

# Conditional shape within each arrival group, using exactly the same noisy histogram.
cell_index=np.arange(112)
subsets={'weekday':cell_index//16<5,'weekend':cell_index//16>=5}
subsets.update({f'hours_{6*i:02}_{6*i+5:02}':(cell_index%16)//4==i for i in range(4)})
parts=[]
for cap in [2,4,8,16]:
 h=vec(tr.groupby('userID').head(cap))
 for eps in [.5,1,4,8,16]:
    releases=[np.maximum(h+np.random.default_rng([818,cap,k]).laplace(0,cap/eps,len(h)),0) for k in range(32)]
    for group,mask in subsets.items():
       if not hold[mask].sum() or not h[mask].sum():continue
       estimates=[tv(v[mask],hold[mask]) for v in releases if v[mask].sum()]
       parts.append((cap,eps,group,int(hold[mask].sum()),len(estimates),tv(vec(tr)[mask],hold[mask]),tv(h[mask],hold[mask]),np.mean(estimates) if estimates else None))
pd.DataFrame(parts,columns='cap epsilon subgroup future_sessions valid_noise_draws raw_TV clipped_TV noisy_TV'.split()).to_csv(out/'privacy_subgroups.csv',index=False)
