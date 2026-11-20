"""Observed EV reporting delays, driver-bounded aggregate releases, and a replayable as-of event join."""
import hashlib,json,sqlite3,tempfile
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from people_data import ROOT,nrel,hashnum
from observations import ratio_ci

def run():
    d=nrel().sort_values('start_date_time').reset_index(drop=True);train=d.cut.eq('train').to_numpy();test=d.cut.eq('test').to_numpy()
    y=d.y.to_numpy();dt=d.start_date_time
    base=np.column_stack([np.sin(dt.dt.hour*np.pi/12),np.cos(dt.dt.hour*np.pi/12),dt.dt.weekday/6])
    x=np.column_stack([base,d.reported/400,d.kwh_requested/25,d.past.eq('often'),d.past.eq('unknown')])
    pred=lambda features:LogisticRegression(C=1,max_iter=200).fit(features[train],y[train]).predict_proba(features)[:,1]
    site=pred(base);individual=pred(x);groups=d.group[test];rows=[]
    # Here the true evaluation target still exists by construction. The synthetic delay hides inputs only.
    for minutes in [0,15,60,120,240,480,1440]:
        timely=(d.request_entry_time+pd.Timedelta(minutes=minutes)<=dt).to_numpy()
        for rule,p in [('clock_only',site),('asof_fallback',np.where(timely,individual,site)),('always_complete_diagnostic',individual)]:
            gain=ratio_ci((site[test]-y[test])**2-(p[test]-y[test])**2,groups)
            rows.append([minutes,rule,int(test.sum()),timely[test].mean(),((p[test]-y[test])**2).mean(),*gain])
    pd.DataFrame(rows,columns='feed_delay_min routing sessions available_rate Brier gain_clock lo hi'.split()).to_csv(ROOT/'results/ev_reporting_delay.csv',index=False)
    # User add/remove adjacency; exactly one 24x2 time bin per session. Clip an individual's contributions.
    ids=d.driverId.astype(str);cells=(dt.dt.hour*2+(dt.dt.weekday>=5).astype(int)).to_numpy()
    users=ids[train].nunique();c=pd.DataFrame({'driver':ids,'cell':cells,'cut':d.cut.to_numpy(),'arrival':dt})
    tr=c[train].copy();tr['rank']=tr.groupby('driver').cumcount();after=tr[tr['rank']<8]
    ref=np.bincount(cells[test],minlength=48);ref=ref/ref.sum();hist=np.bincount(tr.cell,minlength=48);limited=np.bincount(after.cell,minlength=48)
    results=[]
    for name in ['raw','clip8','eps1','eps4','eps8']:
        for s in (range(64) if name.startswith('eps') else [0]):
            eps=float(name[3:]) if name.startswith('eps') else 0
            z=(hist if name=='raw' else limited).astype(float)
            if eps:z+=np.random.default_rng(29111+s).laplace(0,8/eps,len(z))
            z=np.maximum(z,0)+.25;z/=z.sum()
            results.append([name,s,users,len(tr),len(after),test.sum(),.5*abs(z-ref).sum(),-np.sum(ref*np.log(z))])
    res=pd.DataFrame(results,columns='method noise_seed training_users training_sessions clipped_sessions test_sessions TV cross_entropy'.split());res.to_csv(ROOT/'results/ev_privacy.csv',index=False)
    # Event-time and availability-time are retained together. Use a synthetic stream delay; merge replay is idempotent.
    with tempfile.TemporaryDirectory() as temp:
        db=Path(temp)/'asof.sqlite';conn=sqlite3.connect(db)
        conn.executescript('create table records(session integer,kind text,effective integer,available integer,value real,primary key(session,kind,available)); create index cutoff on records(session,available,effective);')
        cols=['id','k'];raw=[]
        for i,row in enumerate(d.itertuples()):
            eff=int(row.request_entry_time.timestamp());arr=int(row.start_date_time.timestamp());dep=int(row.end_date_time.timestamp())
            raw.extend([(i,'reported_minutes',eff,eff,float(row.reported)),(i,'observed_departure',dep,dep,1.),(i,'late_revision',arr,dep+600,float(row.dwell))])
        ins='insert or ignore into records values(?,?,?,?,?)';conn.executemany(ins,raw);conn.commit();count=conn.execute('select count(*) from records').fetchone()[0]
        def snapshot(c,entries):
            return [c.execute('select kind,value from records where session=? and effective<=? and available<=? order by kind',(i,a,a)).fetchall() for i,a in entries]
        eval_ids=np.flatnonzero(test);entries=[(int(i),int(dt.iloc[i].timestamp())) for i in eval_ids];snap=snapshot(conn,entries)
        assert all(len(z)==1 and z[0][0]=='reported_minutes' for z in snap)
        conn.executemany(ins,reversed(raw));conn.commit();conn.close();conn=sqlite3.connect(db)
        assert conn.execute('select count(*) from records').fetchone()[0]==count
        assert snap==snapshot(conn,entries)
        conn.execute("update records set value=value+9999 where kind='late_revision'");conn.commit();assert snap==snapshot(conn,entries)
        conn.close()
    (ROOT/'results/asof_audit.json').write_text(json.dumps(dict(real_sessions=len(d),input_events=len(raw),rows_after_two_deliveries=count,heldout_snapshots=len(entries),future_revision_changes=0,restart_changes=0,duplicate_rows=0,scope='one real published request at arrival, diagnostic future edits and injected delivery delays'),indent=2))
if __name__=='__main__':run()
