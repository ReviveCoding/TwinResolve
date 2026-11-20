"""Independent arithmetic audits. No real row-level records are needed."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parents[1];o=root/'outputs'
sys.path.insert(0,str(root/'src'))
from common import interval
def close(x,y):np.testing.assert_allclose(x,y,atol=1e-9,rtol=1e-9)
def get(d,**keys):
    q=d
    for k,v in keys.items():q=q[q[k]==v]
    assert len(q)==1,keys
    return q.iloc[0]

def verify():
    for f in ['protocol','diagnostic_addendum','integration_protocol']:
        assert hashlib.sha256((root/(f+'.json')).read_bytes()).hexdigest()==(root/(f+'.sha256')).read_text().split()[0]
    lock=json.loads((o/'controller_lock.json').read_text());assert lock['test_panels']==128
    with np.load(root/'banks/confirmation.npz') as z:
        assert z['y'].shape==(128,8,3,2,7,6);assert (z['y'][...,4]==0).all()
        assert set(map(tuple,z['meta'][:,:,:2].reshape(-1,2)))=={(1,2),(2,3),(3,1)}
    with np.load(root/'banks/train.npz') as z:
        assert not ({(1,2),(2,3),(3,1)} & set(map(tuple,z['meta'][:,:,:2].reshape(-1,2))))
    d=pd.read_csv(o/'T8_panels.csv.gz')
    a=d[(d.split=='confirmation')&(d.days=='mean')].pivot(index='panel',columns='method',values='unmet')
    c=pd.read_csv(o/'T8_contrasts.csv')
    for name,b in [('selective','matched_joint'),('selective','uniform_joint'),('same_shrinkage_selective','matched_joint'),('matched_joint','matched_old_joint')]:
        v=get(c,split='confirmation',days='mean',method=name,baseline=b)
        close(interval(a[b]-a[name]),[v.gain,v.lo,v.hi])
    check=get(c,split='confirmation',days='mean',method='selective',baseline='matched_joint')
    assert 0<check.lo<check.hi<.1 and check.cost_hi<.02
    ab=pd.read_csv(o/'T3_T4_intervals.csv');q=ab.query("method=='abc'");assert len(q)==4
    close(q.coverage+q.early_miss+q.late_miss,np.ones(len(q)))
    assert int(ab.query("method=='abc' and endpoint=='duration'").sessions.sum())==4915
    real=pd.read_csv(o/'T1_T2_current.csv');assert real.query("slice=='all' and horizon_min==5 and model=='wall'").windows.sum()==2683
    z=pd.read_csv(o/'T9_pairs.csv.gz');a=z.pivot(index='pair',columns='method',values='abs_error_A');assert len(a)==1536
    yr=get(pd.read_csv(o/'T9_paired.csv'),method='target_direction',baseline='observable_ridge',subset='all')
    close(interval(a.observable_ridge-a.target_direction),[yr.mae_gain,yr.lo,yr.hi])
    dp=pd.read_csv(o/'D6_cross_panels.csv.gz')
    assert len(dp)==64*12 and dp.violations.max()==0
    z=dp.pivot(index='panel',columns=['behavior','physics'],values='unmet')
    r=get(pd.read_csv(o/'D6_contrasts.csv'),contrast='full_vs_native')
    close(interval(z['case','fixed']-z['abc','hybrid']),[r.gain_kWh,r.lo,r.hi])
    game=pd.read_csv(o/'T7_days.csv.gz');assert game.max_follower_regret.max()==0 and len(game)==512*3
    grid=pd.read_csv(o/'T6_days.csv.gz');assert grid.violations.max()==0 and len(grid)==512*5
    assert len(pd.read_csv(o/'D4_rebates.csv').query("rule=='optional_targeted'"))==9
    assert len(json.loads((root/'inputs/sources.json').read_text()))==7
    return {'sources':7,'primary_families':9,'diagnostic_and_integration_groups':6,'tested_sites':2,'real_session_holdout':4915,'current_windows_test':2683,'confirmatory_panels':128,'confirmatory_fleets':16384,'integrated_arms':12,'integrated_fleets':8192,'verified':True}
if __name__=='__main__':print(json.dumps(verify(),indent=2))
