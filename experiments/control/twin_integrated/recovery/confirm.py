"""Complete the predeclared five-seed primary model using the preserved physical replays."""
import gc
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import evaluate as ev
from actions import control_targets, dataset, fit, inputs_for, observer_for
from run_config import CFG, DATA, OUT, W, sha
from trees import CONTROL

NAME = "main_1111_avg"


def fit_primary():
    z, state, moves, labels, _, debt, cars, signs, step_targets = dataset("fit")
    utility = control_targets(z)
    for seed in CFG["model_seeds"]:
        final = W / f"main_1111_{seed}.head"
        if final.exists():
            continue
        observer = observer_for(1, 1, seed, "main")
        inputs = inputs_for(state, moves, debt, cars, signs, observer, 1)
        head = fit(inputs, labels, step_targets, utility, seed, 1, 1, "main")
        tmp = final.with_suffix(".tmp")
        ev.torch.save(head.state_dict(), tmp)
        os.replace(tmp, final)
        print(f"Primary seed {seed} fitted", flush=True)
    dataset.cache_clear()
    gc.collect()


def evaluate_locked(split, threshold):
    ev.predict_split(split, "main")
    data = dataset(split)[0]
    selected, choices, diagnostics = ev.operate(split, NAME, threshold)
    base = data["controls"][:, CONTROL.index("mix_draw")]
    np.testing.assert_array_equal(base, data["leaf"][:, 0, 0])
    np.testing.assert_array_equal(selected, data["leaf"][np.arange(len(base)), choices[0], choices[1]])
    if not np.isfinite(selected).all() or np.any(selected[:, 3]):
        raise ValueError("Invalid candidate outcome")
    panels = {name: ev.tail_and_means(data, data["controls"][:, i]) for i, name in enumerate(CONTROL)}
    panels[NAME] = ev.tail_and_means(data, selected)
    metric_names = ["unmet", "cost", "service", "tail", "harm_share", "violations", "gross_help", "gross_harm"]
    outputs = []
    for name, ref in panels.items():
        differences = ev.ci(panels[NAME] - ref, split)
        for i, metric in enumerate(metric_names):
            outputs.append([split, name, metric, ref[:, i].mean(), panels[NAME][:, i].mean(), *differences[i]])
    cols = ["split", "reference", "metric", "reference_mean", "candidate_mean", "delta", "lo95", "hi95"]
    table = pd.DataFrame(outputs, columns=cols)
    table.to_csv(OUT / f"verified_{split}_paired.csv", index=False)
    np.savez_compressed(OUT / f"verified_{split}_panels.npz", **panels)
    np.savez_compressed(OUT / f"verified_{split}_choices.npz", first=choices[0], second=choices[1])
    (OUT / f"verified_{split}_diagnostics.json").write_text(json.dumps(diagnostics, indent=2))
    print(table[(table.reference == "mix_draw") & table.metric.isin(["unmet", "tail", "cost"])].to_string(index=False), flush=True)


def main():
    print("runtime", ev.torch.__version__, flush=True)
    fit_primary()
    for name in ["development", "calibration"]:
        ev.predict_split(name, "main")
    ev.tuning()
    lock = json.loads((OUT / "lock.json").read_text())
    threshold = lock["threshold"]
    print("Locked on development and calibration", threshold, flush=True)
    for name in ["confirmation", "stress"]:
        evaluate_locked(name, threshold)
        dataset.cache_clear()
        gc.collect()
    digest = {}
    for name in CFG["splits"]:
        digest[name] = sha(DATA / f"{name}_tree.npz")
    manifest = {"torch": ev.torch.__version__, "threshold": threshold, "ensemble": NAME,
                "primary_weights": {k: v for k, v in lock["model_hashes"].items() if k.startswith("main_1111_")},
                "tree_sha256": digest}
    (OUT / "verified_primary_manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
