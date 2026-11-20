"""Cluster-level secondary randomization-style sensitivity and development dispersion."""
import json
import numpy as np
import pandas as pd
import experiment as exp


def tests(items,seed=184):
    x=np.stack(items,axis=1)
    rnd=np.random.default_rng(seed).choice([-1,1],size=(50000,len(x)))
    obs=np.abs(x.mean(0))
    raw=(1+(np.abs(rnd@x/len(x))>=obs).sum(0))/(1+len(rnd))
    order=np.argsort(raw);adj=np.empty_like(raw)
    adj[order]=np.minimum(1,np.maximum.accumulate(raw[order]*(len(raw)-np.arange(len(raw)))))
    return raw,adj


def run():
    root=exp.ROOT/'results'; data=pd.read_csv(root/'sim_panels.csv.gz');bank=np.load(exp.ROOT/'cache/paired_bank.npz')
    for k,n in exp.SPLITS.items():assert bank[k+'_x'].shape[:2]==(n,8)
    subset=data[data.budget.eq(1)].groupby(['split','group','arm']).unmet_kwh.mean().unstack()
    dev=subset.loc['dev']
    selected=dev[['uniform','high_loss','high_uncertainty','learning_progress']].mean().idxmin()
    names=['no_repair',selected,'no_extra_observation','random_observation']
    held=subset.loc['ood'];diffs=[(held[k]-held.TwinResolve).to_numpy() for k in names]
    raw,adj=tests(diffs)
    d=dev.same_info_joint-dev.TwinResolve
    jsonout={'test':'two-sided Monte Carlo sign flips of seed-averaged paired panel effects; 50,000 draws; Holm across 4 secondary tests',
             'comparisons':{k:{'mean':v.mean(),'p':p,'p_holm':h} for k,v,p,h in zip(names,diffs,raw,adj)},
             'development_sd_kwh':d.std(ddof=1),'normal_approx_mde_80pct_at_64_panels':(1.96+.842)*d.std(ddof=1)/8}
    (root/'secondary_inference.json').write_text(json.dumps(jsonout,indent=2))

if __name__=='__main__':run()
