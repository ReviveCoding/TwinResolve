"""Aggregate arrival fidelity without treating gaps in the JPL archive as zero demand."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import gammaln
from scipy.stats import poisson

from real import load_sessions


def fit():
    s=load_sessions()
    s=s[s.eligible].copy()
    s['ut_hour']=s.arr.dt.floor('h')
    zone='America/Los_Angeles'
    lo=pd.Timestamp('2018-05-07',tz=zone).tz_convert('UTC')
    hi=pd.Timestamp('2020-06-01',tz=zone).tz_convert('UTC')
    times=pd.date_range(lo,hi,freq='h',inclusive='left')
    hours=pd.DataFrame({'ut_hour':times,'day':times.tz_convert(zone).dayofweek,
                        'hour':times.tz_convert(zone).hour,'date':times.tz_convert(zone).strftime('%Y-%m-%d')})
    def counts(site):
        hist=s[s.site.eq(site)].groupby('ut_hour').size()
        return hours.ut_hour.map(hist).fillna(0).to_numpy()
    cal=counts('caltech')
    train=(hours.date<'2019-07-29').to_numpy()
    g=hours[train].copy();g['n']=cal[train]
    global_rate=g.n.mean()
    population=g.groupby('hour').n.mean()
    cell=g.groupby(['day','hour']).n.agg(['sum','count'])
    rates={(d,h):(v['sum']+8*population[h])/(v['count']+8) for (d,h),v in cell.iterrows()}
    forecasts=[('constant_poisson',np.full(len(hours),global_rate)),('hour_of_day',hours.hour.map(population).to_numpy()),
               ('weekday_hour_partial_pool',np.array([rates[d,h] for d,h in zip(hours.day,hours.hour)]))]
    rows=[]
    # The frozen JPL session archive includes these complete UTC date blocks.
    # Trim a full local day at both boundaries of each block for midnight ambiguity.
    jmask=((hours.date>='2019-05-02')&(hours.date<'2019-12-31'))|((hours.date>='2020-02-02')&(hours.date<'2020-05-31'))
    local_count=counts('jpl')
    for name,mu in forecasts:
        for site,y,m in [('caltech',cal,(hours.date>='2020-02-03').to_numpy()),('jpl',local_count,jmask.to_numpy())]:
            rate=np.maximum(mu[m],1e-8);obs=y[m];lo,hi=poisson.ppf(.1,rate),poisson.ppf(.9,rate)
            daily=pd.DataFrame({'day':hours.loc[m,'date'],'obs':obs,'mean':rate}).groupby('day').sum()
            rows.append([name,site,len(obs),len(daily),obs.mean(),rate.mean(),abs(rate-obs).mean(),
                         (rate-obs*np.log(rate)+gammaln(obs+1)).mean(),((obs>=lo)&(obs<=hi)).mean(),
                         abs(daily.obs-daily['mean']).mean()])
    pd.DataFrame(rows,columns=['model','site','hours','days','mean_observed','mean_forecast','hourly_mae','poisson_nll','central80_coverage','daily_count_mae']).to_csv('results/population_arrivals.csv',index=False)

if __name__=='__main__':fit()
