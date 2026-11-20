"""Recover vehicle-level outcomes for the frozen policies using the original physical replay."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys,hashlib,json
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
REV=ROOT/'twin_dispatch_revision'
sys.path.insert(0,str(REV))
import native
from native import e,k,metrics
native.HERE=REV/'meter'

def replay(job):
    rows,par,dow,draw,limits=job
    xs=e.design(rows,int(dow))
    blank=np.zeros((int(xs[:,1].max()-xs[:,0].min()),8))
    i,r=[(0,'h4_price'),(0,'h6_price'),(1,'h6_price')][draw]
    h=k.RULES[r][0];p=k.spec(par[i],r)
    e.LIB[h].set_limits(8,4,5,8)
    result=[metrics(e.run(xs,p,h,blank,blank,limit=0,mode=md)[0],len(rows)) for md in [0,3]]
    core=k.spec(par[0],'n4')
    for mode in [2,4]:
        _,_,mid,peak=limits
        e.LIB[4].set_limits(0,0,peak,mid)
        result.append(metrics(e.run(xs,core,4,blank,blank,limit=0,mode=mode)[0],len(rows)))
    return np.stack(result)
def go():
    for split,target in [('field','requested'),('boulder_clean','delivered')]:
        data=ROOT/'twin_integrated/data'
        with np.load(data/f'{split}_worlds.npz') as z:d=dict(z)
        keys=pd.read_csv(data/f'{split}_keys.csv',keep_default_na=False)
        idx=keys.index[keys.target.eq(target)&keys.lag.isin(['sampled_capped','ten_min'])].to_numpy()
        locked=json.loads((REV/'sllf_matched/locked.json').read_text())
        def which(site,station,day):
            word=f"{locked['seed']}|{site}|{station}|{day}".encode()
            u=int.from_bytes(hashlib.sha256(word).digest()[:8],'big')/2**64
            return locked['day_rules'][int(u>=locked['first_probability'])]
        schedule=[which(a.site,a.station,a.day) for a in keys.loc[idx].itertuples()]
        jobs=((d['fleets'][i,:d['n'][i]],d['theta'][i],d['dow'][i],int(d['meta'][i,4]),rule) for i,rule in zip(idx,schedule))
        with ProcessPoolExecutor(max_workers=4,initializer=native.init) as p:y=np.stack(list(p.map(replay,jobs,chunksize=16)))
        old=pd.read_csv(REV/'meter_budget_external'/f'{split}_days.csv.gz',keep_default_na=False)
        for key in ['site','day','station','lag','target','week','n']:
            np.testing.assert_array_equal(keys.loc[idx,key],old[key])
        for i,role in enumerate(['base','candidate']):
            np.testing.assert_allclose(y[:,i,0],old[role+'_unmet'],atol=1e-7)
        assert np.isfinite(y).all() and not np.any(y[:,:,3])
        np.savez_compressed(HERE/f'{split}.npz',fleet=d['fleets'][idx],n=d['n'][idx],outcome=y,matched_peak=[r[-1] for r in schedule])
        keys.loc[idx].to_csv(HERE/f'{split}_keys.csv.gz',index=False)
        print(split,len(idx),flush=True)
if __name__=='__main__':go()
