"""Retrospective upper bounds within the 21 measured site rules. These optima are in-sample."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "data" / "site_revision"


def rule_means(source):
    records = []
    for (site, target, lag, rule), rows in source.groupby(["site", "target", "lag", "rule"]):
        means = np.average(rows[["unmet", "cost", "service"]], axis=0, weights=rows.n)
        records.append((site, target, lag, rule, *means))
    return pd.DataFrame(records, columns=["site", "target", "lag", "rule", "unmet", "cost", "service"])


def solve(groups, rules, budget):
    constraints = []
    rhs = []
    for group in groups:
        s = group.set_index("rule").loc[rules]
        baseline = s.loc["n4"]
        constraints.extend([np.r_[s.unmet - baseline.unmet, 1],
                            np.r_[s.cost - baseline.cost, 0],
                            np.r_[baseline.service - s.service, 0]])
        rhs.extend([0, budget, .0015])
    objective = np.r_[np.zeros(len(rules)), -1.]
    opt = linprog(objective, A_ub=constraints, b_ub=rhs, A_eq=[np.r_[np.ones(len(rules)), 0]],
                  b_eq=[1.], bounds=[(0, 1)] * len(rules) + [(0, None)], method="highs")
    if not opt.success:
        raise RuntimeError(opt.message)
    w = opt.x[:-1]
    assert np.all(np.array(constraints) @ opt.x <= np.array(rhs) + 1e-8)
    return opt.x[-1], {key: float(x) for key, x in zip(rules, w) if x > 1e-8}


def run():
    counts = rule_means(pd.read_csv(DEST / "test_days.csv.gz"))
    rules = sorted(counts.rule.unique())
    assert len(rules) == 21
    rows = []
    for site, bysite in counts.groupby("site"):
        scenarios = {key: g for key, g in bysite.groupby(["target", "lag"])}
        for label, groups in [("reported_measured_lag", [scenarios["requested", "sampled_capped"]]),
                              ("all_targets_and_lags", list(scenarios.values()))]:
            for budget in [0, .01, .02, .03, .05]:
                optimum, weights = solve(groups, rules, budget)
                rows.append([site, label, len(groups), budget, optimum, json.dumps(weights, sort_keys=True)])
    frame = pd.DataFrame(rows, columns=["site", "scenarios", "n_scenarios", "mean_cost_budget",
                                       "optimistic_gain_ceiling", "retrospective_mix"])
    frame.to_csv(DEST / "retrospective_frontier.csv", index=False)
    return frame


if __name__ == "__main__":
    result = run()
    print(result.loc[result.mean_cost_budget == .02].drop(columns="retrospective_mix").to_string(index=False))
