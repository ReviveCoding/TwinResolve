"""Compare site adaptation against the published monitoring rule and the earlier marginal-product model."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sites import ROOT,IN,OUT,read_sessions
from evaluate4 import weights
def main(folder,rawfile):
    d=read_sessions(folder);week=pd.read_csv(OUT/'site_weeks.csv');choice=pd.read_csv(OUT/'site_scores.csv');old=pd.read_csv(IN/'original_monitor_days.csv')
    original=pd.read_csv(rawfile,usecols=['sessionID','connectionTime','disconnectTime']);z=d.merge(original,left_on='session_id',right_on='sessionID')
    z['arrival_seconds']=(z.arrival-pd.to_datetime(z.connectionTime,utc=True,format='mixed')).dt.total_seconds().abs()
    z['departure_seconds']=(z.departure-pd.to_datetime(z.disconnectTime,utc=True,format='mixed')).dt.total_seconds().abs()
    chk=z.groupby(['site','stage']).agg(matched_sessions=('arrival_seconds','size'),max_arrival_difference_seconds=('arrival_seconds','max'),max_departure_difference_seconds=('departure_seconds','max')).reset_index();chk.to_csv(OUT/'clock_agreement.csv',index=False)
    assert chk.iloc[:,-2:].to_numpy().max()==0
    tr=d[d.stage.eq('train')&d.site.eq('caltech')&d.report].copy();tr['high']=tr.request>=21.42;arr=[]
    for site in ('caltech','jpl'):
        for target in ('short4','joint'):
            cfg=choice[choice.site.eq(site)&choice.target.eq(target)&choice.stage.eq('test')&choice.locked].iloc[0]
            w=week[week.site.eq(site)&week.target.eq(target)&week.stage.eq('test')&week.method.eq(cfg.method)].set_index('week')
            if target=='short4':
                zz=old[old.site.eq(site)].copy();zz['week']=zz.week.str[:10]
                controls={m:g.groupby('week').squared_error.sum() for m,g in zz.groupby('method')}
            else:
                ss=d[d.site.eq(site)&d.stage.eq('test')&d.report].copy()
                truth=ss.joint.to_numpy(float);cell=ss.cell.to_numpy();counts=tr.groupby('cell').size().reindex(range(16),fill_value=0).to_numpy();priors=[]
                for field in ('early','high','joint'):
                    g=tr.groupby('cell')[field].sum().reindex(range(16),fill_value=0).to_numpy()
                    priors.append(((g+24*tr[field].mean())/(counts+24))[cell])
                wk=ss.week.map(lambda t:str(t.date()))
                controls={k:pd.Series((p-truth)**2,index=ss.index).groupby(wk).sum() for k,p in [('previous_independent',priors[0]*priors[1]),('previous_joint',priors[2])]}
            for k,g in controls.items():
                g=g.loc[w.index];eff=(g-w.brier_sum).to_numpy();W=weights(len(w),328);confidence=np.quantile((W@eff)/(W@w.n.to_numpy()),[.025,.975])
                arr.append((site,target,k,cfg.method,int(w.n.sum()),g.sum()/w.n.sum(),cfg.brier,eff.sum()/w.n.sum(),*confidence))
    pd.DataFrame(arr,columns='site target prior chosen sessions prior_brier chosen_brier gain lo hi'.split()).to_csv(OUT/'strong_forecast_comparison.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('sessions',type=Path);p.add_argument('raw',type=Path);a=p.parse_args();main(a.sessions,a.raw)
