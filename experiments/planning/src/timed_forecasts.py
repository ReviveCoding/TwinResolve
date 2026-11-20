"""Measure the value of a timely request in the same population still connected at each cutoff."""
import argparse,ast
from pathlib import Path
import numpy as np
import pandas as pd
from sites import ROOT,OUT,gitblob,read_sessions,table,metric
def main(folder,rawfile):
    assert gitblob(rawfile.read_bytes())=='f00ca261f8f2de14d6797db0ce2e23ad2f691fec'
    d=read_sessions(folder);d=d[d.site.eq('caltech')&d.report].copy()
    raw=pd.read_csv(rawfile,usecols=['sessionID','userInputs']).set_index('sessionID')
    assert d.session_id.isin(raw.index).all()
    arr=[]
    for z in d.itertuples():
        entry=raw.loc[z.session_id,'userInputs'];items=[]
        if isinstance(entry,str):
            for e in ast.literal_eval(entry):
                tm=pd.to_datetime(e.get('modifiedAt'),utc=True,errors='coerce');req=e.get('kWhRequested')
                if pd.notna(tm) and req is not None and np.isfinite(float(req)) and float(req)>0:items.append((tm,float(req)))
        items.sort(key=lambda e:e[0]);start=z.arrival
        row=[]
        for delay in (0,5,15):
            valid=[v for t,v in items if t<=min(start+pd.Timedelta(minutes=delay),z.departure)]
            row.append(2 if not valid else int(valid[-1]>=21.42))
        arr.append(row)
    for i,delay in enumerate((0,5,15)):d['flag'+str(delay)]=np.asarray(arr)[:,i]
    rows=[]
    for delay in (0,5,15):
        eligible=d[d.minutes>delay].copy();flag='flag'+str(delay)
        eligible['final_high']=(eligible.request>=21.42).astype(int)
        for stage in ('dev','cal','test'):
            chunks=[]
            for week,t in eligible[eligible.stage.eq(stage)].groupby('week'):
                past=eligible[(eligible.departure<week)&(eligible.departure>=week-pd.Timedelta(days=28))]
                hist=eligible[eligible.stage.eq('train')];baseline=table(hist,'joint');prior=table(past,'joint',baseline,24) if len(past) else baseline
                probs={'clock':prior[t.cell.to_numpy()]}
                for method,field in [('asof',flag),('retrospective','final_high')]:
                    perflag={};ps=np.empty(len(t))
                    for f in t[field].unique():
                        h=hist[hist[field].eq(f)];r=past[past[field].eq(f)]
                        initial=table(h,'joint',baseline,16) if len(h) else baseline
                        # Shrink the flag-specific prior toward current cell risk when the whole site shifts.
                        init=(initial+.60*(prior-baseline)).clip(.001,.999)
                        post=table(r,'joint',init,16) if len(r) else init
                        pred=t[field].eq(f).to_numpy();ps[pred]=post[t.loc[pred,'cell'].to_numpy()]
                    probs[method]=ps
                yy=t.joint.to_numpy(float)
                for name,p in probs.items():
                    b,l=metric(yy,p);chunks.append((str(week.date()),name,len(t),b.sum(),l.sum(),p.sum(),sum(yy)))
            frame=pd.DataFrame(chunks,columns='week method n br ll ps events'.split());ref=frame[frame.method.eq('clock')].set_index('week')
            for name,g in frame.groupby('method'):
                z=g.set_index('week');n=z.n.sum();effect=(ref.loc[z.index,'br']-z.br).to_numpy();ix=np.random.default_rng(611).integers(0,len(z),(4000,len(z)));lo,hi=np.quantile(effect[ix].sum(1)/z.n.to_numpy()[ix].sum(1),[.025,.975])
                rows.append((stage,delay,name,n,len(z),z.events.sum()/n,z.ps.sum()/n,z.br.sum()/n,z.ll.sum()/n,effect.sum()/n,lo,hi))
    pd.DataFrame(rows,columns='stage delay method sessions weeks observed predicted brier logloss gain_clock lo hi'.split()).to_csv(OUT/'timed_forecast_scores.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('sessions',type=Path);p.add_argument('raw',type=Path);a=p.parse_args();main(a.sessions,a.raw)
