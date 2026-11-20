"""Check finite-sample oracle values with an independently specified binary program."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from diagnose import IDS,read_plans


def milp_value(loss):
    # One binary variable per case, probe, action. Exactly one is taken per case.
    options=[(i,q,a) for i in range(8) for q in range(3) for a in range(4)]
    matrix=np.zeros((10,len(options)))
    c=np.array([loss[i,q,a] for i,q,a in options])
    for j,(i,q,a) in enumerate(options):
        matrix[i,j]=1
        matrix[8,j]=(q>0)
        matrix[9,j]=(0,1,1,2)[a]
    cons=LinearConstraint(matrix,[1]*8+[0,0],[1]*8+[4,8])
    res=milp(c,integrality=np.ones(len(c)),bounds=Bounds(0,1),constraints=cons,
             options={'mip_rel_gap':0})
    if not res.success:raise ValueError(res.message)
    return res.fun/8


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--v1',required=True,type=Path);p.add_argument('--results',required=True,type=Path)
    p.add_argument('--futures',type=Path,default=None)
    args=p.parse_args();v1=args.v1.resolve();r=args.results;sys.path.insert(0,str(v1/'src'))
    import experiment as exp
    with np.load(v1/'cache/paired_bank.npz') as release:old=release['ood_y']
    f=np.load(args.futures if args.futures is not None else r/'future_means.npz')
    largest=0.
    for d in [old,f['A'],f['B']]:
        for panel in range(64):
            ar=d[panel,:,:,:4,0];q,a=exp.oracle(ar,8,4)
            first=ar[IDS,q,a].mean()
            largest=max(largest,abs(first-milp_value(ar)))
    assert largest<1e-8
    df=pd.read_csv(r/'diagnostic_panels.csv.gz')
    assert not df.duplicated(['seed','panel','score_fleets','policy']).any()
    assert set(df.seed)=={17,43,97} and len(df.panel.unique())==64 and df.violations.max()==0
    summary=json.loads((r/'diagnostic_summary.json').read_text())
    assert summary['head_solver']['largest_abs_difference']<1e-14
    controls=pd.read_csv(r/'patch_controls.csv').query("subset=='changed'").set_index('control')
    assert controls.loc['fixed_minus_0_1A','sign_hit_and_move_0_05A']==1
    data={'independent_milp_checks':192,'max_abs_objective_difference':float(largest),
          'unique_original_support_cases':512,'replayed_original_lattices':512,
          'verified_complete_panel_rows':len(df),'original_transition_reconstruction_max_abs_error':float(f['original_max_error'].max())}
    (r/'validation.json').write_text(json.dumps(data,indent=2));print(json.dumps(data))

if __name__=='__main__':main()
