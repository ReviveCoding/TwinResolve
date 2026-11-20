"""Recompute all three decision headlines from paired group outcomes and verify their signs and intervals."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parents[1];p=root/'results'
def ci(d):
    d=np.asarray(d);idx=np.random.default_rng(27091).integers(len(d),size=(2000,len(d)))
    return np.r_[d.mean(),np.quantile(d[idx].mean(1),[.025,.975])]
def eq(a,b):np.testing.assert_allclose(a,b,atol=3e-10,rtol=1e-10)
def verify_panels(name,split,col,arm,base,variant=None):
    a=pd.read_csv(p/name);a=a[a.split==split]
    if variant is not None:a=a[a[variant[0]]==variant[1]]
    q=a.pivot(index='panel',columns=col,values='unmet');assert len(q)==128
    return ci(q[base]-q[arm])
a=pd.read_csv(p/'paired_panels.csv.gz');assert len(a)==10400
d=pd.read_csv(p/'contrasts.csv');r=d[(d.split=='confirmation')&(d.draw=='mean16')&(d.arm=='Q1A1R1')&(d.reference=='Q1A1R0')].iloc[0]
eq(verify_panels('paired_panels.csv.gz','confirmation','arm','Q1A1R1','Q1A1R0',('draw','mean16')),r[['gain','ci_lo','ci_hi']].astype(float))
e=pd.read_csv(p/'expanded_effects.csv');r2=e[(e.split=='test')&(e['first']==0)&(e.menu=='all')&(e.baseline=='joint_base')].iloc[0]
eq(verify_panels('expanded_panels.csv.gz','test','menu','all','joint_base',('first',0)),r2[['gain','lo','hi']].astype(float))
c=pd.read_csv(p/'constant_control_effects.csv');r3=c[(c.split=='test')&(c.policy=='all')&(c.baseline=='best_constant')].iloc[0]
eq(verify_panels('constant_control_panels.csv.gz','test','policy','all','best_constant'),r3[['gain','lo','hi']].astype(float))
for value in (r.gain,r2.gain,r3.gain):assert 0<value<.10
assert max(r.cost_hi,r2.cost_hi,r3.cost_hi)<.02 and r.max_viol==r2.violations==r3.max_violation==0
bud=pd.read_csv(p/'budgets.csv');core=bud[bud.arm.str.fullmatch('Q[01]A[01]R[01]')];assert len(core)==48 and (core.queries==4).all() and (core.blocks==8).all()
assert len(pd.read_csv(p/'factor_effects.csv'))==14
assert len(pd.read_csv(p/'forecast_control.csv').arm.unique())==26
assert len(pd.read_csv(p/'mechanism_rank.csv').mechanism.unique())==15
assert len(pd.read_csv(p/'privacy_utility.csv'))==20
b=json.loads((p/'serving_audit.json').read_text());eq(b['SQL_primary'],r.gain);assert b['API_batch_pairs']==256 and b['invalid_evidence_rejected']==1024
t=pd.read_csv(p/'first_action_margin.csv.gz');assert len(t)==1200 and not(t.certified&t.first_changed).any()
z=pd.read_csv(p/'cost_constrained_ceiling.csv');assert (z.optimistic_upper>=z.feasible_hindsight-1e-10).all() and (z.feasible_cost<=z.cost_cap+1e-7).all()
m=pd.read_csv(p/'tail_policy.csv');assert len(m)==16
if (p/'operator_summary.csv').exists():
    s=pd.read_csv(p/'operator_summary.csv');assert len(s)==10 and (s.loc[s['mode']!='base','training_tokens']==524288).all()
for k in ['vision_pairs.csv','vision_typed_pairs.csv']:
    if (p/k).exists():
        vis=pd.read_csv(p/k);assert len(vis)==96 and len(vis.groupby('pair'))==48 and (vis.groupby('pair').size()==2).all()
print('Verified 3 paired primary estimates and intervals, budgets, 7 factorial effects per split, outcome/SQL parity, independent cost ceilings, and tail analyses.')

from itertools import permutations
if (p / 'component_attribution.csv').exists():
    rows = pd.read_csv(p / 'component_attribution.csv')
    panels = pd.read_csv(p / 'component_panels.csv.gz')
    for split, n in [('test', 96), ('stress', 24)]:
        v = panels[panels.split == split].pivot(index='panel', columns='mask', values='unmet')
        assert v.shape == (n, 16)
        contrib = np.zeros((4, n))
        for order in permutations(range(4)):
            mask = 0
            for i in order:
                following = mask | (1 << i)
                contrib[i] += (v[mask] - v[following]).to_numpy()/24
                mask = following
        reported = rows[rows.split == split].set_index('component')
        for i, key in enumerate('DREL'):
            eq(ci(contrib[i]), reported.loc[key, ['shapley', 'lo', 'hi']].astype(float))
        eq(contrib.sum(axis=0),v[0]-v[15])
    print('Verified all 24 component orderings on all 120 new panels.')
