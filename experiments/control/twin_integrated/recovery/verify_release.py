"""Independently reconstruct the two held-out five-minute comparisons with NumPy."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
METRICS = ("unmet", "cost", "service", "tail", "harm_share", "violations", "gross_help", "gross_harm")
REFERENCES = ("v2_4h", "matched_4h", "uniform_4h", "neutral_6h", "tariff_6h", "mix_draw",
              "mix_expectation", "sLLF_raw", "sLLF_constrained", "no_query", "blind_query",
              "learned_query", "late_query", "timely_query", "perfect_input_mpc")


def panel_scores(data, result):
    previous = data["controls"][:, 0, 4:]
    panel, context = data["meta"][:, :2].T
    scores = []
    for panel_id in np.unique(panel):
        include = panel == panel_id
        worst = []
        for case in np.unique(context[include]):
            items = include & (context == case)
            loss = np.maximum(previous[items] - result[items, 4:], 0).ravel()
            count = int(np.ceil(len(loss) * .1))
            worst.append(np.sort(loss)[-count:].mean())
        gain = result[include, 4:] - previous[include]
        scores.append([*result[include, :3].mean(0), np.mean(worst), (gain < -.1).mean(),
                       result[include, 3].max(), np.maximum(gain, 0).mean(), np.maximum(-gain, 0).mean()])
    return np.asarray(scores)


def check(split):
    tree_path = ROOT / "data" / f"{split}_tree.npz"
    record = json.loads((OUT / "verified_primary_manifest.json").read_text())
    assert hashlib.sha256(tree_path.read_bytes()).hexdigest() == record["tree_sha256"][split]
    with np.load(tree_path) as archive:
        data = {key: archive[key] for key in ("controls", "n", "leaf", "meta")}
    count = len(data["n"])
    base = data["controls"][:, REFERENCES.index("mix_draw")]
    np.testing.assert_array_equal(base, data["leaf"][:, 0, 0])
    assert (data["n"] == 8).all()
    with np.load(OUT / f"verified_{split}_choices.npz") as choices:
        first, second = choices["first"], choices["second"]
        assert first.shape == second.shape == (count,)
        result = data["leaf"][np.arange(count), first, second]
    assert np.isfinite(result).all() and (result[:, 3] == 0).all()
    score = panel_scores(data, result)
    n = len(score)
    rng_seed = int.from_bytes(hashlib.sha256(split.encode()).digest()[:4], "little")
    weights = np.random.default_rng(rng_seed).multinomial(n, np.full(n, 1/n), size=10000) / n
    with (OUT / f"verified_{split}_paired.csv").open() as source:
        table = {(r["reference"], r["metric"]): r for r in csv.DictReader(source)}
    for i, name in enumerate(REFERENCES):
        ref = panel_scores(data, data["controls"][:, i])
        difference = score - ref
        bounds = np.quantile(weights @ difference, [.025, .975], axis=0)
        summary = np.vstack([ref.mean(0), score.mean(0), difference.mean(0), bounds]).T
        for metric, values in zip(METRICS, summary):
            row = table[name, metric]
            recorded = [float(row[k]) for k in ("reference_mean", "candidate_mean", "delta", "lo95", "hi95")]
            np.testing.assert_allclose(values, recorded, atol=1e-6, rtol=5e-7)
    best_possible = data["leaf"][:, :, :, 0].min((1, 2)).astype(float)
    with (OUT / "verified_action_upper_bound.csv").open() as source:
        row = next(r for r in csv.DictReader(source) if r["split"] == split)
    np.testing.assert_allclose((base[:, 0] - best_possible).mean(), float(row["max_mean_gain"]), atol=1e-6)
    print(f"{split}: {count} days, {n} panels, {len(REFERENCES) * len(METRICS)} metric rows verified.")


if __name__ == "__main__":
    manifest = json.loads((OUT / "verified_primary_manifest.json").read_text())
    for weight, digest in manifest["primary_weights"].items():
        assert hashlib.sha256((ROOT / "weights" / weight).read_bytes()).hexdigest() == digest
    for split_name in ("confirmation", "stress"):
        check(split_name)
