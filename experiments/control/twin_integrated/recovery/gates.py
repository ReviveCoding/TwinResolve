"""Apply the frozen primary and legacy operational conditions to paired interval results."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"


def evaluate(split):
    with (OUT / f"verified_{split}_paired.csv").open() as source:
        tab = {(r["reference"], r["metric"]): r for r in csv.DictReader(source)}
    results = []

    def gate(reference, metric, column, direction, cutoff, family):
        value = float(tab[reference, metric][column])
        passes = {"lt": value < cutoff, "le": value <= cutoff, "ge": value >= cutoff}[direction]
        results.append([split, family, reference, metric, column, direction, cutoff, value, passes])

    gate("mix_draw", "tail", "hi95", "lt", 0, "primary_tail")
    gate("mix_draw", "unmet", "hi95", "le", .01, "primary_shortfall_noninferiority")
    gate("mix_draw", "unmet", "hi95", "lt", 0, "shortfall_superiority")
    for name in ("v2_4h", "matched_4h", "uniform_4h"):
        gate(name, "unmet", "delta", "le", -.10, "legacy_shortfall_size")
        gate(name, "unmet", "hi95", "lt", 0, "legacy_shortfall_sign")
        gate(name, "cost", "hi95", "le", .02, "legacy_cost")
    for name in ("neutral_6h", "tariff_6h"):
        gate(name, "unmet", "hi95", "lt", 0, "strong_six_hour")
    gate("v2_4h", "service", "lo95", "ge", -.0015, "legacy_service")
    gate("v2_4h", "harm_share", "hi95", "le", .18, "legacy_harmed_share")
    gate("mix_draw", "violations", "candidate_mean", "le", 0, "physical_violations")
    return results


if __name__ == "__main__":
    rows = evaluate("confirmation") + evaluate("stress")
    with (OUT / "verified_operational_gates.csv").open("w") as target:
        w = csv.writer(target)
        w.writerow(["split", "condition", "reference", "metric", "statistic", "operator", "threshold", "value", "passes"])
        w.writerows(rows)
    for row in rows:
        if not row[-1]:
            print(row[0], row[1], row[2], row[-2])
