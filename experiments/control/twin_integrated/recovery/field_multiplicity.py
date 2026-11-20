"""Exploratory paired week sign-flip sensitivity, with Holm correction within each source family."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "results"


def run(split):
    df = pd.read_csv(OUT / f"verified_{split}_days.csv.gz", keep_default_na=False)
    records = []
    for i, (index, group) in enumerate(df.groupby(["site", "target", "lag"], sort=True)):
        weekly = group.assign(kwh=group.unmet * group.n).groupby("week").kwh.sum().to_numpy()
        obs = abs(weekly.sum())
        rng = np.random.default_rng(261121984 + i)
        count = 0
        for _ in range(25):
            sign = rng.integers(0, 2, size=(2000, len(weekly)), dtype=np.int8) * 2 - 1
            count += (np.abs(sign @ weekly) >= obs - 1e-12).sum()
        records.append([*index, len(weekly), weekly.sum() / group.n.sum(), (1 + count) / 50001])
    cols = ["site", "target", "lag", "weeks", "delta_kWh", "p_two_sided"]
    table = pd.DataFrame(records, columns=cols).sort_values("p_two_sided", kind="stable")
    raw = table.p_two_sided.to_numpy() * np.arange(len(table), 0, -1)
    table["holm_p"] = np.minimum(1, np.maximum.accumulate(raw))
    table.sort_values(["site", "target", "lag"]).to_csv(OUT / f"verified_{split}_holm.csv", index=False)
    print(split, sum((table.holm_p <= .05) & (table.delta_kWh < 0)), "improvements after Holm out of", len(table))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        run(name)
