"""Preserve analysis-ready, paired vehicle rows, using only baseline features for slice membership."""
import json
import numpy as np
import pandas as pd
from slices import HERE,get_sim,subjects
if __name__=='__main__':
    root=HERE/'inputs';root.mkdir(exist_ok=True)
    for name in ['confirmation','stress']:
        for old,pre in [(True,'dev'),(False,'holdout')]:
            f=get_sim(name,old);f.to_csv(root/f'{pre}_{name}.csv.gz',index=False)
    for split in ['field','boulder_clean']:
        keys=pd.read_csv(HERE/f'{split}_keys.csv.gz',keep_default_na=False)
        with np.load(HERE/f'{split}.npz') as z:f,n,y=z['fleet'],z['n'],z['outcome']
        rows=[]
        for (site,lag),sub in keys.groupby(['site','lag'],sort=True):
            ix=sub.index
            d=subjects(f[ix],n[ix],sub.week.to_numpy(),y[ix,0],y[ix,1])
            ok=np.arange(f.shape[1])[None,:]<n[ix,None]
            for j,k in [(2,'plain_sllf'),(3,'matched_sllf')]:
                d[k]=np.maximum(0,f[ix,:,3]-y[ix,j,4:])[ok]
            d['site']=site;d['lag']=lag;rows.append(d)
        pd.concat(rows,ignore_index=True).to_csv(root/f'public_{split}.csv.gz',index=False)
