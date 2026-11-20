"""Budget sensitivity, selection on development only. Main gates and locked choices are preserved."""
import json
import numpy as np,pandas as pd
from setup_kernel import ROOT
from score import ci
def run():
    rows=[]
    for src in ['tie','reserve']:
        z=lambda part:np.load(ROOT/'inputs'/f'{src}_{part}.npz')['scores']
        t=z('tune');f=z('confirm');refs=[0,-2,-1];score=[min(np.mean(t[:,r,0]-t[:,i,0]) for r in refs) for i in range(t.shape[1]-2)]
        limit=np.array([max(ci(t[:,i,1]-t[:,r,1])[2] for r in refs) for i in range(t.shape[1]-2)])
        for budget in [.005,.010,.015,.017,.020,.025,.030,.040,.060]:
            eligible=np.flatnonzero(limit<=budget)
            if not len(eligible):rows.append([src,budget,0,-1,'no eligible policy',*[np.nan]*6]);continue
            best=eligible[np.argmax(np.array(score)[eligible])]
            for ref,idx in zip(['v2_selective','matched_joint','uniform'],refs):
                rows.append([src,budget,len(eligible),best,ref,*ci(f[:,idx,0]-f[:,best,0]),*ci(f[:,best,1]-f[:,idx,1])])
    pd.DataFrame(rows,columns='study dev_cost_budget eligible selected reference gain lo hi cost_add cost_lo cost_hi'.split()).to_csv(ROOT/'results/cost_frontier.csv',index=False)
if __name__=='__main__':run()
