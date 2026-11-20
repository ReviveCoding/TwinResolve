"""Trace-driven counterfactual replay with true request update times and a common controller refresh schedule."""
import argparse,ast,ctypes,hashlib,json,subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from sites import ROOT,OUT,read_sessions,gitblob
from banks4 import SRC,WORK
from evaluate4 import weights
SPECS=[(0,'zero',0.)]+[(t,m,w) for t in (0,5,15) for m in ('request','departure','both') for w in (.25,.5,1.)]
def build():
    s=(SRC/'dispatch_generated.cpp').read_text()
    for a,b in [('void replay_extended(','void replay_record('),('pars+5*a','pars+8*a'),('i*11','i*20'),('11*i','20*i'),('t==int(rows[20*i+1]));','t==int(rows[20*i+1])||t==int(rows[20*i+11])||t==int(rows[20*i+14])||t==int(rows[20*i+17]));'),('double rem=max(0.,r[4]*exp(u[1])-energy[i]);','int off=11+3*int(u[5]); bool visible=t>=int(r[off]); double request=r[4], stay=r[2]; if(visible && r[off+1]>0) request+=(r[off+1]-request)*u[6]; if(visible && r[off+2]>0) stay+=(r[off+2]-stay)*u[7]; double rem=max(0.,request*exp(u[1])-energy[i]);'),('round(r[2]*exp(u[0]))','round(stay*exp(u[0]))'),('double*o=output+6*a;','double*o=output+(6+n)*a;for(int j=0;j<n;j++)o[6+j]=max(0.,rows[20*j+3]-energy[j]);')]:
        assert a in s,a;s=s.replace(a,b)
    p=WORK/'record.cpp';p.write_text(s);lib=WORK/'record.so';subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(p),'-o',str(lib)],check=True)
    dll=ctypes.CDLL(str(lib));pt=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS');dll.replay_record.argtypes=[pt,ctypes.c_int,pt,ctypes.c_int,pt];dll.replay_record.restype=None;return dll
def prepare(folder,rawfile):
    assert gitblob(rawfile.read_bytes())=='f00ca261f8f2de14d6797db0ce2e23ad2f691fec'
    data=read_sessions(folder);raw=pd.read_csv(rawfile,usecols=['sessionID','userInputs']).set_index('sessionID')
    d=data[data.site.eq('caltech') & data.report].copy();tr=d[d.stage.eq('train')];other=d[~d.stage.eq('train')].sort_values(['arrival','session_id'])
    lookup={}
    for c in range(16):
        cell=tr[tr.cell.eq(c)];n=len(cell);lookup[c]=[(n*cell[k].median()+24*tr[k].median())/(n+24) if n else tr[k].median() for k in ('minutes','request')]
    rows=[]
    for z in other.itertuples():
        a=z.arrival.tz_convert('America/Los_Angeles');mid=a.normalize();mins=(a-mid).total_seconds()/60
        start=int(np.ceil(mins/5));end=max(start+1,int(np.ceil((z.departure-mid).total_seconds()/300)))
        cap=int.from_bytes(hashlib.sha256(('vehicle_response|'+z.session_id).encode()).digest()[:4],'little')
        phase=int.from_bytes(hashlib.sha256(z.station_id.encode()).digest()[:4],'little')%3
        stay,req=lookup[z.cell];evse=24. if cap%5==0 else 32.;arr=[start,end,stay/5,z.request,req,evse,evse*(.88+(cap%9)/100),.82,cap%2,.4,phase]
        items=[];v=raw.loc[z.session_id,'userInputs']
        if isinstance(v,str):
            for e in ast.literal_eval(v):
                mod=pd.to_datetime(e.get('modifiedAt'),utc=True,errors='coerce')
                if pd.notna(mod):items.append((mod,e))
        items.sort(key=lambda x:x[0])
        for delay in (0,5,15):
            cut=a+pd.Timedelta(minutes=delay);use=[e for t,e in items if t<=min(cut,z.departure)]
            e=use[-1] if use else {};k=e.get('kWhRequested');t=pd.to_datetime(e.get('requestedDeparture'),utc=True,errors='coerce')
            duration=(t-a).total_seconds()/300 if pd.notna(t) else 0
            arr.extend((int(np.ceil((cut-mid).total_seconds()/300)),float(k) if k and float(k)>0 else 0,np.clip(duration,0,288)))
        rows.append((z.stage,str(a.date()),str(z.week.date()),arr))
    return rows
def evaluate(records,stage,lib):
    rr=pd.DataFrame([r for r in records if r[0]==stage],columns=['stage','date','week','spec'])
    p=np.array([[0,0,0,0,0,(0,5,15).index(t),w if mode in ('request','both') else 0,w if mode in ('departure','both') else 0] for t,mode,w in SPECS],dtype=float)
    rows=[]
    for date,g in rr.groupby('date'):
        values=np.array(g.spec.tolist());week=g.week.iloc[0]
        for i in range(0,len(g),8):
            day=values[i:i+8];n=len(day);out=np.empty((len(p),n+6));lib.replay_record(np.ascontiguousarray(day),n,p,len(p),out)
            assert np.all(out[:,4]==0) and np.allclose(out[:,6:].mean(1),out[:,0],atol=1e-10)
            delta=out[:,6:]-out[:1,6:]
            for j in range(len(p)):rows.append([week,j,n,out[j,0]*n,out[j,1]*n,out[j,2]*n,(delta[j]>.1).sum(),out[j,4]])
    raw=pd.DataFrame(rows,columns='week arm n gaps costs met harmed violations'.split());z=raw.groupby(['week','arm']).sum().reset_index();return z
def summarize(z):
    out=[];r=z[z.arm==0].set_index('week')
    for j,(t,kind,w) in enumerate(SPECS):
        d=z[z.arm==j].set_index('week');assert (d.n==r.n).all();n=d.n.sum();ww=weights(len(d),3894);den=ww@d.n.to_numpy()
        gain=(r.gaps-d.gaps).to_numpy();cost=(d.costs-r.costs).to_numpy()
        ci=lambda v:(v.sum()/n,*np.quantile((ww@v)/den,[.025,.975]))
        out.append((j,t,kind,w,n,len(d),d.gaps.sum()/n,d.costs.sum()/n,d.met.sum()/n,d.harmed.sum()/n,*ci(gain),*ci(cost),d.violations.sum()))
    return pd.DataFrame(out,columns='arm deadline mode w n weeks unmet cost met harm01 gain lo hi extra_cost cost_lo cost_hi violations'.split())
def main(folder,raw):
    d=prepare(folder,raw);lib=build();frames=[];weeks=[]
    for stage in ('dev','cal','test'):
        if stage=='test':
            dev=frames[0];cal=frames[1];ok=cal.loc[(cal.cost_hi<=.02)&(cal.violations==0),'arm'];chosen=int(dev[dev.arm.isin(ok)].sort_values(['unmet','arm']).iloc[0].arm)
            (ROOT/'locks'/'record_replay_choice.json').write_text(json.dumps({'arm':chosen,'spec':SPECS[chosen]}))
        v=evaluate(d,stage,lib);score=summarize(v);score['stage']=stage;v['stage']=stage;frames.append(score);weeks.append(v)
    rr=pd.concat(frames);rr['locked']=rr.arm==chosen;rr.to_csv(OUT/'record_replay.csv',index=False);pd.concat(weeks).to_csv(OUT/'record_replay_weeks.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('sessions',type=Path);p.add_argument('raw',type=Path);a=p.parse_args();main(a.sessions,a.raw)
