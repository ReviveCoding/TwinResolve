"""Evaluate the archived decision rules using the same locked forecasts and actions."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import evaluate as ev
from run_config import CFG, OUT

PRIMARY = "main_1111_avg"
RULES = {
    "exact_joint": 0, "frozen_exact": 0, "arbitrary_cut": 0,
    "single_risk": 0, "only_graph": 0, "uncertified": None,
    "lower_only": None, "upper_only": None, "always_exact": None,
}
METRICS = ["unmet", "cost", "service", "tail", "harm_share", "violations",
           "gross_help", "gross_harm"]


def compare(split, threshold):
    data = ev.dataset(split)[0]
    with np.load(OUT / f"verified_{split}_panels.npz") as summaries:
        primary = summaries[PRIMARY]
    with np.load(OUT / f"verified_{split}_choices.npz") as choices:
        reference = np.stack([choices["first"], choices["second"]], axis=1)
    records = []
    spec = [(name, PRIMARY, name, threshold if t is None else t) for name, t in RULES.items()]
    spec.extend((f"seed_{s}", f"main_1111_{s}", "learn", threshold) for s in CFG["model_seeds"])
    for name, model, rule, t in spec:
        result, chosen, diagnostic = ev.operate(split, model, t, rule)
        panels = ev.tail_and_means(data, result)
        intervals = ev.ci(primary - panels, split)
        match = np.all(np.stack(chosen, axis=1) == reference, axis=1).mean()
        for metric, val, comparison, (delta, low, high) in zip(METRICS, primary.mean(0), panels.mean(0), intervals):
            records.append([split, name, metric, comparison, val, delta, low, high, match,
                            diagnostic.get("geometry_violations")])
    columns = ["split", "alternative", "metric", "alternative_mean", "candidate_mean", "delta",
               "lo95", "hi95", "two_actions_match_fraction", "alternative_geometry_violations"]
    pd.DataFrame(records, columns=columns).to_csv(OUT / f"verified_{split}_decisions.csv", index=False)
    print(split, "completed", len(spec), flush=True)
    ev.dataset.cache_clear()


if __name__ == "__main__":
    th = json.loads((OUT / "lock.json").read_text())["threshold"]
    for s in ["confirmation", "stress"]:
        compare(s, th)
