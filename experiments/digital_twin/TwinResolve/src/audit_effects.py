"""Paired secondary analyses and a continuous perfect-information feasibility bound."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

import experiment as exp


def capacity_bound(cars):
    """Maximum physically optimistic energy with deadlines, feeder, phase, constant vehicle caps."""
    arrival = cars[:, 0].astype(int) + cars[:, 8].astype(int)
    departure = cars[:, 1].astype(int)
    bounds = sorted(set(arrival) | set(departure))
    cells = [(i, j) for j, t in enumerate(bounds[:-1]) for i in range(len(cars))
             if arrival[i] <= t < departure[i]]
    if not cells:
        return float(cars[:, 3].mean())
    n, m = len(cars), len(bounds) - 1
    A = np.zeros((n + 4 * m, len(cells)))
    dt = np.diff(bounds) * 208 / 12000
    b = np.r_[cars[:, 3], np.tile([64, 32, 32, 32], m) * np.repeat(dt, 4)]
    upper = []
    for c, (i, j) in enumerate(cells):
        A[i, c] = A[n+4*j, c] = A[n+4*j+1+int(cars[i, 10]), c] = 1
        upper.append((0, dt[j] * min(cars[i, 5], cars[i, 6])))
    sol = linprog(-np.ones(len(cells)), A_ub=A, b_ub=b, bounds=upper, method='highs')
    if not sol.success:
        raise RuntimeError(sol.message)
    return max(0., (cars[:, 3].sum() + sol.fun) / n)


def bounds_for_panel(g, logged):
    rng = np.random.default_rng(np.random.SeedSequence([20261119, list(exp.SPLITS).index('ood'), g]))
    unpermuted = []
    for j in range(8):
        h, p = exp.REF[(g*8+j) % 3]
        sh, sp = rng.integers(1, 4, 2)
        history = [exp.day(rng, h, p, sh, sp) for _ in range(7)]
        day = exp.day(rng, h, p, sh, sp)
        obs = exp.support_signals(rng, history)
        unpermuted.append((day, obs))
    rows = []
    for case, idx in enumerate(rng.permutation(8)):
        day, obs = unpermuted[idx]
        b = capacity_bound(day)
        records = logged.loc[(g, case)]
        for v in records.itertuples():
            par = exp.offsets(obs[v.probe][1], *exp.ACTIONS[v.action])
            actual = exp.simulate(day, np.array([par]))[0, 0]
            if abs(actual - v.unmet) > 1e-8 or b > actual + 1e-8:
                raise ValueError((g, case, v.arm, b, actual, v.unmet))
        rows.append({'group':g, 'case':case, 'unavoidable_lower_bound_kwh':b,
                     'reference_demand_kwh':day[:,3].mean()})
    return rows


def run():
    results = exp.ROOT / 'results'
    f = pd.read_csv(results/'sim_panels.csv.gz')
    c = pd.read_csv(results/'sim_cases.csv.gz')
    allbud = f[f.budget.eq(1)]
    pool = ['uniform', 'high_loss', 'high_uncertainty', 'learning_progress']
    dev = allbud[allbud.split.eq('dev') & allbud.arm.isin(pool)].groupby('arm').unmet_kwh.mean()
    rival = dev.idxmin()
    s = allbud[allbud.split.eq('ood')].groupby(['group','arm']).mean(numeric_only=True)
    our = s.xs('TwinResolve',level='arm')
    comp = []
    for arm in (rival,'no_repair','no_extra_observation','random_observation','hindsight_oracle'):
        baseline = s.xs(arm,level='arm')
        comp.append([arm,*exp.bootstrap((baseline.unmet_kwh-our.unmet_kwh).to_numpy())])
    diag = c[c.split.eq('ood')].pivot(index=['seed','group','case','h','p'],columns='arm',values='unmet')
    diag['benefit'] = diag.same_info_joint-diag.TwinResolve
    strata = []
    for (h,p), group in diag.reset_index().groupby(['h','p']):
        effect = group.groupby('group').benefit.mean().to_numpy()
        strata.append([int(h),int(p),group[['group','case']].drop_duplicates().shape[0],*exp.bootstrap(effect)])
    exp.compile_native()
    exp.init_worker()
    locked = c[c.split.eq('ood')].set_index(['group','case']).sort_index()
    limits = pd.DataFrame(row for g in range(64) for row in bounds_for_panel(g,locked))
    limits.to_csv(results/'physical_bound_cases.csv.gz',index=False)
    out = {'development_best_simple':rival, 'development_scores':dev.to_dict(),
           'ood_secondary':[dict(zip(['baseline','mean','ci_low','ci_high'],r)) for r in comp],
           'ood_by_regime':[dict(zip(['behavior','physics','unique_cases','mean','ci_low','ci_high'],r)) for r in strata],
           'physical_relaxation':{'mean_unavoidable_lower_bound_kwh':limits.unavoidable_lower_bound_kwh.mean(),
           'mean_reference_demand_kwh':limits.reference_demand_kwh.mean(),
           'cases_with_positive_lower_bound':int((limits.unavoidable_lower_bound_kwh>1e-6).sum()),
           'cases':len(limits),'matched_replays':len(locked),
           'selective_gap_to_optimistic_bound':our.unmet_kwh.mean()-limits.unavoidable_lower_bound_kwh.mean()},
           'full_budget_mean':our[['queries','blocks','mpc_solves','fulfillment','peak_kw']].mean().to_dict()}
    (results/'supplemental_effects.json').write_text(json.dumps(out,indent=2))


if __name__=='__main__':
    run()
