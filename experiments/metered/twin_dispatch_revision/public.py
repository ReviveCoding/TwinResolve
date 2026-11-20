"""External session replays for the frozen all-guardrails candidate. Session-weighted weekly CIs."""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from native import HERE,BASE,init,e,k,metrics

def day(job):
    rows,params,dow,draw,arm=job
    xs=e.design(rows,int(dow)); zeros=np.zeros((int(xs[:,1].max()-xs[:,0].min()),8))
    idx,rule=[(0,'h4_price'),(0,'h6_price'),(1,'h6_price')][draw]
    h=k.RULES[rule][0];pars=k.spec(params[idx],rule)
    c,m,p=map(int,arm.split('_')[1:])
    e.LIB[h].set_limits(c,m,p,8)
    out=[metrics(e.run(xs,pars,h,zeros,zeros,limit=0,mode=mode)[0],len(rows)) for mode in [0,3]]
    assert not out[0][3] and not out[1][3]
    return np.array(out)[:,:3]

def evaluate(split,arm):
    data=BASE/'data';w=np.load(data/f'{split}_worlds.npz')
    df=pd.read_csv(data/f'{split}_keys.csv',keep_default_na=False)
    mask=(df.target==('delivered' if split=='boulder_clean' else 'requested')) & df.lag.isin(['sampled_capped','ten_min'])
    df=df[mask].copy();ii=df.index
    jobs=((wfleets[i,:n[i]],wtheta[i],dow[i],meta[i,4],arm) for i in ii)
    wfleets,wtheta,dow,meta,n=[w[j] for j in ('fleets','theta','dow','meta','n')]
    with ProcessPoolExecutor(max_workers=4,initializer=init) as pool:
        res=np.stack(list(pool.map(day,jobs,chunksize=16)))
    previous=pd.read_csv(BASE/'results'/f'verified_{split}_days.csv.gz')
    np.testing.assert_allclose(previous.iloc[ii].base_unmet,res[:,0,0],atol=2e-6,rtol=1e-6)
    for j,key in enumerate(['unmet','cost','service']):
        df[key]=res[:,1,j]-res[:,0,j];df['base_'+key]=res[:,0,j];df['candidate_'+key]=res[:,1,j]
    df.to_csv(HERE/f'{split}_days.csv.gz',index=False)
    records=[]
    for (site,lag),g in df.groupby(['site','lag']):
        for j,key in enumerate(['unmet','cost','service']):
            weekly=g.assign(total=g.n*g[key]).groupby('week')[['total','n']].sum()
            size=len(weekly); rng=np.random.default_rng(326016)
            weight=rng.multinomial(size,np.full(size,1/size),size=10000)
            draws=(weight@weekly.total)/(weight@weekly.n)
            records.append([site,lag,len(g),g.n.sum(),size,key,np.average(g['base_'+key],weights=g.n),np.average(g['candidate_'+key],weights=g.n),weekly.total.sum()/weekly.n.sum(),*np.quantile(draws,[.025,.975])])
    pd.DataFrame(records,columns=['site','lag','days','sessions','weeks','metric','base','candidate','delta','lo','hi']).to_csv(HERE/f'{split}_results.csv',index=False)
    print(split,len(df),flush=True)

if __name__=='__main__':
    import argparse
    import native
    parser=argparse.ArgumentParser()
    parser.add_argument('--variant',choices=['simple','meter','meter_budget'],default='simple')
    variant=parser.parse_args().variant
    base=HERE
    native.HERE=base if variant=='simple' else base/'meter'
    HERE={'simple':base,'meter':base/'meter','meter_budget':base/'meter_budget_external'}[variant]
    HERE.mkdir(exist_ok=True)
    key='energy_at_budget' if variant=='meter_budget' else 'policy'
    arm=json.loads((native.HERE/'locked.json').read_text())[key]
    for s in ['field','boulder_clean']:evaluate(s,arm)
