"""Forward-only site monitoring for the real event 'depart within four hours'."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

source, raw, out = map(Path, sys.argv[1:4]);sys.path.insert(0,str(source/'src'))
from observed import sessions
from common import interval

d = sessions(raw).copy()
d['day'] = d.arrival.dt.tz_convert('America/Los_Angeles').dt.normalize()
d['cell'] = (d.hour // 3).astype(int) * 2 + (d.dow >= 5).astype(int)
d['event'] = (d.duration <= 240).astype(float)
train = d[(d.site=='caltech') & (d.cut=='tr')];rate=train.event.mean()
table=train.groupby('cell').event.agg(['sum','count'])
d['base']=d.cell.map((table['sum']+20*rate)/(table['count']+20)).fillna(rate)
d['residual']=d.event-d.base
by_day=[];groups=[]
for site,part in d.groupby('site'):
    for (split,day),today in part.groupby(['cut','day']):
        if split not in ('dev','test'):continue
        start=day-pd.Timedelta(days=14)
        known=part[(part.departure<day)&(part.departure>=start)]
        count=len(known);shift=known.residual.sum()/(count+30) if count>=30 else 0.
        by_day.append(dict(site=site,split=split,day=day,known=count,shift=shift,eligible=count>=30));groups.append(today)
log=pd.DataFrame(by_day)
dev=log[(log.site=='caltech')&(log.split=='dev')&log.eligible]
threshold=float(dev['shift'].abs().quantile(.95));records=[]
for i,z in enumerate(by_day):
    if z['split']!='test':continue
    today=groups[i];p=today.base.to_numpy();y=today.event.to_numpy();delta=z['shift']
    alert=z['eligible'] and abs(delta)>threshold
    study={'unchanged':p,'rolling':np.clip(p+delta,0,1),'alert_then_update':np.clip(p+(delta if alert else 0),0,1)}
    for method,score in study.items():
        l=(score-y)**2
        records.append([z['site'],str(z['day'].date()),str(today.week.iloc[0]),method,len(y),z['known'],delta,alert,l.sum(),np.abs(score-y).sum()])
cols='site day week method sessions prior_completed residual alarm squared_error absolute_error'.split()
log2=pd.DataFrame(records,columns=cols);log2.to_csv(out/'arrival_monitor_days.csv',index=False)
result=[]
for site,local in log2.groupby('site'):
    base=local[local.method=='unchanged'].groupby('week').agg({'squared_error':'sum','sessions':'sum'}).sort_index()
    for method,part in local.groupby('method'):
        per=part.groupby('week').squared_error.sum().reindex(base.index)
        effect=(base.squared_error-per)/base.sessions
        gain,lo,hi=interval(effect.to_numpy(),weights=base.sessions.to_numpy());alerts=part[part.alarm]
        result.append((site,method,int(part.sessions.sum()),len(part),len(base),len(alerts),alerts.day.min() if len(alerts) else '',int((part.prior_completed>=30).sum()),threshold,part.squared_error.sum()/part.sessions.sum(),gain,lo,hi))
pd.DataFrame(result,columns='site method sessions days weekly_blocks alert_days first_alert eligible_days dev_threshold brier gain lo hi'.split()).to_csv(out/'arrival_monitor.csv',index=False)
