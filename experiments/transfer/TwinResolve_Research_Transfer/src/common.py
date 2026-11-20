from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs'
OUT.mkdir(exist_ok=True)

def interval(values,seed=27091,weights=None):
    values=np.asarray(values,float)
    weights=np.ones(len(values)) if weights is None else np.asarray(weights,float)
    good=np.isfinite(values)&(weights>0)
    v,w=values[good],weights[good]
    if not len(v):return (float('nan'),)*3
    rng=np.random.default_rng(seed)
    ids=rng.integers(len(v),size=(2000,len(v)))
    effect=(v*w)[ids].sum(1)/w[ids].sum(1)
    return (float(np.average(v,weights=w)),*map(float,np.quantile(effect,[.025,.975])))

def grouped_effect(values,group):
    import pandas as pd
    d=pd.DataFrame(dict(v=values,g=group)).groupby('g').v.agg(['mean','size'])
    return interval(d['mean'],weights=d['size'])

def interval_score(y,q):
    lo,hi=q[:,0],q[:,-1]
    return hi-lo+10*(np.maximum(lo-y,0)+np.maximum(y-hi,0))
