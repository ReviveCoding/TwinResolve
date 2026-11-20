"""Sensitivity comparison to a conventional sLLF policy tuned to the candidate's spending level."""
import json
from itertools import combinations
from pathlib import Path
import numpy as np
import native,study
from contrasts import panel_scores
import pandas as pd

D=Path(__file__).resolve().parent
def main():
    meters=json.loads((D/'meter/locked.json').read_text())
    arms=[a for a in study.ARMS if a[0]=='sllf']
    vals=[]; targets=[]; bases=[]
    for s in ['confirmation','stress']:
        z=np.load(D/f'tune_{s}.npz'); a=list(z['names']); m=np.load(D/'meter'/f'tune_{s}.npz')
        vals.append(z['panels'][:,[a.index(study.label(x)) for x in arms],:2].mean(0))
        targets.append(m['panels'][:,list(m['names']).index(meters['energy_at_budget']),1].mean())
        bases.append(z['panels'][:,a.index('mix'),0].mean())
    vals=np.stack(vals); targets=np.array(targets); choices=[]
    for i,j in combinations(range(len(arms)),2):
        costs=vals[:,[i,j],1]
        w=[0.,1.]
        for a,b,t in zip(costs[:,0],costs[:,1],targets):
            if abs(a-b)>1e-10:w.append(np.clip((t-b)/(a-b),0,1))
        for p in w:
            cost=p*costs[:,0]+(1-p)*costs[:,1]
            if np.any(cost>targets+1e-9):continue
            outcomes=p*vals[:,i,0]+(1-p)*vals[:,j,0]
            choices.append((max(outcomes-bases), i,j,float(p)))
    _,i,j,p=min(choices); pair=[arms[i],arms[j]]
    output=D/'sllf_matched';output.mkdir(exist_ok=True)
    (output/'locked.json').write_text(json.dumps({'day_rules':pair,'first_probability':p,'calibration_mean_cost_ceiling':list(targets),'seed':561841},indent=2))
    study.HERE=output
    records=[]
    for ix,s in enumerate(['confirmation','stress']):
        world=output/f'{s}_worlds.npz'
        if not world.exists():world.symlink_to(Path('..')/world.name)
        study.measure(s,False,pair)
        z=np.load(output/f'new_{s}.npz');n=list(z['names']);o=z['outcomes'];meta=z['meta']
        rng=np.random.default_rng([561841,ix]);which=np.where(rng.random(len(o))<p,n.index(study.label(pair[0])),n.index(study.label(pair[1])))
        result=o[np.arange(len(o)),which]
        m=np.load(D/'meter'/f'new_{s}.npz'); mn=list(m['names'])
        cand=m['outcomes'][:,mn.index(meters['energy_at_budget'])]
        info={'controls':o[:,:1],'meta':meta}
        ps=panel_scores(info,result);pc=panel_scores(info,cand);diff=pc-ps
        L=len(ps);bs=np.random.default_rng(326015).multinomial(L,np.full(L,1/L),10000)/L
        lo,hi=np.quantile(bs@diff,[.025,.975],axis=0)
        for k,key in enumerate(['unmet','cost','service','tail','harm_share','violations']):
            records.append([s,key,ps[:,k].mean(),pc[:,k].mean(),diff[:,k].mean(),lo[k],hi[k]])
        np.savez_compressed(output/f'assignments_{s}.npz',arm_indices=which,outcomes=result,ref_panels=ps,policy_panels=pc)
    pd.DataFrame(records,columns=['split','metric','sllf','candidate','delta','lo','hi']).to_csv(output/'matched.csv',index=False)
if __name__=='__main__':main()
