"""Recompute the primary estimates directly from the distributed data, without external inputs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def check_simulation():
    folder = DATA / "revision"
    lock = json.loads((folder / "lock.json").read_text())
    primary = lock["chosen"]["primary"]
    mix = lock["actions"][primary]
    results = pd.read_csv(folder / "effects.csv")
    checked = 0
    for split in ("confirmation", "stress"):
        bank = np.load(folder / f"bank_{split}.npz")
        names = bank["arms"].tolist()
        panels = bank["scores"].mean(axis=1)
        policy = sum(weight * panels[:, names.index(arm)] for arm, weight in mix.items())
        n = len(policy)
        mult = np.random.default_rng(41133).multinomial(n, np.full(n, 1/n), size=10000) / n
        rows = results.query("split == @split and method == @primary and evaluation == 'expected'")
        for row in rows.itertuples():
            if row.reference not in names:
                continue
            base = panels[:, names.index(row.reference)]
            diffs = np.column_stack((base[:, 0] - policy[:, 0], policy[:, 1] - base[:, 1],
                                     100 * (policy[:, 2] - base[:, 2]), 100 * policy[:, 9]))
            actual = np.vstack((diffs.mean(axis=0), np.quantile(mult @ diffs, [.025, .975], axis=0))).T
            expected = [[row.gain, row.lo, row.hi], [row.extra_cost, row.cost_lo, row.cost_hi],
                        [row.service_pp, row.service_lo, row.service_hi], [row.harm_pct, row.harm_lo, row.harm_hi]]
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-9)
            assert row.violations == policy[:, 4].max() == 0
            checked += 1
    assert checked == 10
    return checked


def check_sites():
    folder = DATA / "site_revision"
    locks = json.loads((folder / "lock.json").read_text())["local"]
    raw = pd.read_csv(folder / "test_days.csv.gz")
    effects = pd.read_csv(folder / "effects.csv")
    rows = effects.query("method == 'local' and reference == 'n4'")
    for row in rows.itertuples():
        site, target, lag = row.site, row.target, row.lag
        subset = raw.query("site == @site and target == @target and lag == @lag")
        base = subset[subset.rule == "n4"].sort_values("day").reset_index(drop=True)
        cols = ["unmet", "cost", "service"]
        policy = sum(w * subset[subset.rule == rule].set_index("day").loc[base.day, cols].to_numpy()
                     for rule, w in locks[site].items())
        delta = (policy - base[cols].to_numpy()) * np.array([-1, 1, 100])
        groups, idx = np.unique(base.week, return_inverse=True)
        session_counts = np.bincount(idx, weights=base.n)
        sums = np.column_stack([np.bincount(idx, weights=base.n * x) for x in delta.T])
        n = len(groups)
        draws = np.random.default_rng(8206).multinomial(n, np.full(n, 1/n), size=5000)
        boot = (draws @ sums) / (draws @ session_counts)[:, None]
        actual = np.vstack([sums.sum(axis=0)/session_counts.sum(), np.quantile(boot, [.025, .975], axis=0)]).T
        expected = [[row.gain, row.lo, row.hi], [row.extra_cost, row.cost_lo, row.cost_hi],
                    [row.service_pp, row.service_lo, row.service_hi]]
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-9)
        assert len(base) == row.days and base.n.sum() == row.sessions
    assert len(rows) == 18
    return len(rows)


def check_text():
    a = pd.read_csv(DATA / "requests_frozen.csv")
    b = pd.read_csv(DATA / "text_revision_frozen.csv")
    assert len(a) == 48 and len(b) == 24 and a[["split", "idx"]].drop_duplicates().shape[0] == 48
    d = pd.read_csv(DATA / "text_revision_scores.csv")
    aggregate = pd.read_csv(DATA / "text_revision_summary.csv").set_index("method")
    recomputed = d.groupby("method")[["time_correct", "energy_correct", "exact"]].sum()
    pd.testing.assert_frame_equal(recomputed, aggregate.loc[recomputed.index], check_dtype=False)
    assert len(d) == 24 * 6 and d[d.method == "typed"].exact.all()
    folders = [ROOT / "requests" / s for s in ("development", "holdout")]
    folders.extend(ROOT / "text_revision" / s for s in ("direct", "spans"))
    for folder in folders:
        assert len(list(folder.glob("*.out"))) == len(list(folder.glob("*.txt"))) == 24
        stats = pd.read_csv(folder / "timing.csv")
        assert sorted(stats["index"]) == list(range(24))
    first = pd.read_csv(DATA / "request_dispatch.csv")
    second = pd.read_csv(DATA / "text_revision_dispatch.csv")
    assert len(first) == 2 * 96 * 4 and len(second) == 96 * 6
    assert first.violations.max() == second.violations.max() == 0
    combined = pd.concat([a, b], ignore_index=True)
    distinct_inputs = combined[["text", "arrival"]].drop_duplicates().shape[0]
    assert distinct_inputs == 71 and combined.text.nunique() == 67
    return {"request_cases": len(combined), "distinct_messages_with_arrival": distinct_inputs,
            "distinct_wordings": combined.text.nunique(), "model_responses": 96, "revision_methods": len(aggregate)}


if __name__ == "__main__":
    print(json.dumps({"simulated_primary_comparisons": check_simulation(),
                      "local_site_comparisons": check_sites(), "text": check_text()}, indent=2))
