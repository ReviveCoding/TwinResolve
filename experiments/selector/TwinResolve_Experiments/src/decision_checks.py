"""Exact finite decision experiments and independent-policy diagnostics under the locked controller."""
import argparse,sys,itertools,json,time
from pathlib import Path
import numpy as np
import pandas as pd
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('fresh',type=Path);p.add_argument('vehicles',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
sys.path.insert(0,str(a.source/'src'));from common import interval
e=208*16/12000
def small():
    # x in units of 8 A allocated to A in slot 1. B gets the remainder.
    # In slot 2 the remaining EV receives enough to finish.
    loss=np.array([[(2-x)*e/4,x*e/4] for x in range(3)])
    rows=[]
    for prior,p,r in itertools.product([.2,.5,.8],[.5,.65,.8,.9,.99,1.],[0,.25,.4,.75,1.]):
        prob=np.array([prior,1-prior]);b=np.min(loss@prob)
        joint=[prob*np.array([p,1-p]),prob*np.array([1-p,p])]
        inf=sum(np.min(loss@m) for m in joint);new=(1-r)*b+r*inf
        wait=(loss.min(0)@prob);rows.append((prior,p,r,b,new,b-new,b-wait))
        assert b+1e-12>=new>=wait-1e-12
        if prior==.5:np.testing.assert_allclose(b-new,r*(p-.5)*e/2,atol=1e-12)
    pd.DataFrame(rows,columns='early_prior accuracy timely baseline_unmet observed_unmet gain perfect_information_ceiling'.split()).to_csv(a.out/'timely_information.csv',index=False)
    cols=[]
    for d,q,capacity in itertools.product([0.,e/2,e],[0.,e/2,e],[e/2,e]):
        choices=[(x,y) for x,y in itertools.product(np.arange(3)*e/2,repeat=2) if x+y<=capacity+1e-8]
        both=min(max(0,d-x)+max(0,q-y) for x,y in choices)
        independent=max(0,d-capacity)+max(0,q-capacity)
        cols.append((d,q,capacity,independent,both))
    pd.DataFrame(cols,columns='remaining_a remaining_b shared_capacity independent_lower exact_joint_lower'.split()).to_csv(a.out/'terminal_micro.csv',index=False)
    # Fixed menu of four different first commands on a single-slot two-EV simplified problem.
    rng=np.random.default_rng(98391);rows=[]
    for k in range(1200):
        r=rng.uniform(0,.6,2);steps=np.array([[0,0],[e,0],[0,e],[e/2,e/2]])
        true=lambda demand:np.maximum(demand-steps,0).mean(1)
        base=true(r);rr=np.maximum(0,r+rng.normal(0,.02,2));v=true(rr)
        bound=abs(rr-r).mean();idx=base.argsort(kind='stable');margin=base[idx[1]]-base[idx[0]]
        keep=margin>2*bound;changed=idx[0]!=np.argmin(v)
        assert not (keep and changed)
        rows.append((k,margin,bound,keep,changed))
    pd.DataFrame(rows,columns='scenario margin epsilon certified first_changed'.split()).to_csv(a.out/'first_action_margin.csv.gz',index=False)
    # Identified sets: same 16A record under low/high cap, and common historical energy under swapped unknown demands.
    scenarios=[]
    for old in [8,16,24]:
        for new in [8,16,24,32]:
            opts=np.arange(old,33,.25)
            gain=(np.minimum(opts,new)-old)*208/12000
            scenarios.append(('amp_support',old,new,gain.min(),gain.max()))
    for f in [.25,.5,.75,1.]:
        K0=np.array([.4,.6]);K1=K0[::-1];out=[]
        for R in [K0,K1]:out.append((np.minimum(R,K1)-np.minimum(R,K0)).mean())
        scenarios.append(('missing_demand',f,0,f*.1+(1-f)*min(out),f*.1+(1-f)*max(out)))
    pd.DataFrame(scenarios,columns='test condition_1 condition_2 gain_low gain_high'.split()).to_csv(a.out/'partial_identification.csv',index=False)
def extra():
    choices=pd.read_csv(a.out/'choices.csv.gz');rows=[]
    for split in ['confirmation','stress']:
        z=np.load(a.vehicles/(split+'.npz'));gaps=z['gaps'];n=len(gaps);ii=np.arange(8)
        for seed in [17,43,97]:
            cc=choices[(choices.split==split)&(choices.seed==seed)&(choices.arm=='Q1A1R1')].sort_values(['panel','case']);views=cc.view.to_numpy().reshape(n,8);blocks=cc.blocks.to_numpy().reshape(n,8)
            for g in range(n):
                gg=gaps[g,ii,np.s_[:],0,views[g],:,:].mean(-1)  # cases x future days x arms
                assert gg.shape==(8,16,7)
                match=np.choose(blocks[g],[0,4,3]);base=gg[ii,:,match]
                allowed=[([0] if b==0 else [3] if b==2 else [1,2,4,5,6]) for b in blocks[g]]
                within=[];held=[]
                for j,arms in enumerate(allowed):
                    m=gg[j][:,arms];within.append(base[j].mean()-m.mean(0).min())
                    first=m[:8].mean(0).argmin();second=m[8:].mean(0).argmin()
                    held.append(base[j].mean()-.5*(m[8:,first].mean()+m[:8,second].mean()))
                rows.append((split,seed,g,np.mean(within),np.mean(held)))
    df=pd.DataFrame(rows,columns='split seed panel hindsight_all_strengths independent_halfday_transfer'.split());df.to_csv(a.out/'oracle_strength_panels.csv.gz',index=False)
    rr=[]
    for s,g in df.groupby('split'):
        g=g.groupby('panel').mean(numeric_only=True)
        for c in g.columns.drop('seed'):rr.append((s,c,*interval(g[c])))
    pd.DataFrame(rr,columns='split bound gain lo hi'.split()).to_csv(a.out/'oracle_strength.csv',index=False)
small();extra()
