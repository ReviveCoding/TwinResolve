"""Check the key counts and independently reconstruct the clean Boulder weekly intervals."""
import csv
import gzip
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SEED = json.loads((ROOT / "protocol.json").read_text())["namespace"]


def main():
    with gzip.open(RESULTS / "verified_boulder_clean_days.csv.gz", "rt") as stream:
        days = list(csv.DictReader(stream))
    with (RESULTS / "verified_boulder_clean_paired.csv").open() as stream:
        table = {r["lag"]: r for r in csv.DictReader(stream) if r["metric"] == "unmet"}
    with np.load(RESULTS / "verified_boulder_clean_outcomes.npz") as z:
        diff = z["candidate"][:, 0] - z["base"][:, 0]
        np.testing.assert_allclose(diff, [float(d["unmet"]) for d in days], atol=1e-7)
        np.testing.assert_array_equal(z["first"], [int(d["first"]) for d in days])
        np.testing.assert_array_equal(z["second"], [int(d["second"]) for d in days])
        np.testing.assert_array_equal(z["n"], [int(d["n"]) for d in days])
        assert np.isfinite(z["candidate"]).all() and not np.any(z["candidate"][:, 3])
    for j, lag in enumerate(sorted(table)):
        part = [d for d in days if d["lag"] == lag]
        assert len({(d["day"],d["station"]) for d in part}) == len(part)
        weeks = sorted({d["week"] for d in part})
        totals = {week: np.zeros(2) for week in weeks}
        for row in part:
            n = int(row["n"])
            totals[row["week"]] += np.array([float(row["unmet"]) * n, n])
        week_num, week_den = np.asarray([totals[week] for week in weeks]).T
        g = len(weeks)
        w = np.random.default_rng(SEED + j).multinomial(g, np.full(g, 1/g), size=10000)
        bounds = np.quantile((w @ week_num) / (w @ week_den), [.025, .975])
        values = [week_num.sum() / week_den.sum(), *bounds]
        record = table[lag]
        np.testing.assert_allclose(values, [float(record[k]) for k in ["delta","lo95","hi95"]], atol=1e-8)
        assert int(record["site_days"]) == len(part) and int(record["sessions"]) == week_den.sum()
        print(f"{lag}: {len(part)} station-days, {int(week_den.sum())} sessions, "
              f"{g} weeks, difference and interval verified.")


if __name__ == "__main__":
    main()
