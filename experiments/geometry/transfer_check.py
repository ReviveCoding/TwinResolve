"""Exhaustively compare joint reassignment scores on the same toy networks."""
import argparse
from collections import Counter
from itertools import permutations, product
import json
from pathlib import Path

from verify_design import exact_flow, lost


def change(debt, i, amount):
    edit = list(debt)
    edit[i] += amount
    return tuple(edit)


def run():
    totals = Counter()
    matrix = Counter()
    penalty_gaps = Counter()
    first_mismatch = None
    for ends in product((1, 2, 3), repeat=3):
        for capacity in product((1, 2), repeat=3):
            for debt in product((1, 2, 3), repeat=3):
                h = lost(ends, capacity, debt)
                _, must, may = exact_flow(ends, capacity, debt)
                after_restoring = [change(debt, i, -1) for i in range(3)]
                reduced_may = [exact_flow(ends, capacity, new)[2] for new in after_restoring]
                scores = []
                for i, j in permutations(range(3), 2):
                    new = change(after_restoring[i], j, 1)
                    actual = h - lost(ends, capacity, new)
                    base_score = int(must[i]) - int(may[j])
                    updated = int(must[i]) - int(reduced_may[i][j])
                    assert actual == updated
                    matrix[base_score, actual] += 1
                    if first_mismatch is None and base_score != actual:
                        first_mismatch = {"departures": ends, "capacities": capacity, "debt": debt,
                                          "restore_index": i, "postpone_index": j, "score_at_original": base_score,
                                          "true_joint_gain": actual, "loss_before": h, "loss_after": h - actual}
                    scores.append((base_score, actual))
                # Always allow no change. Only make an exchange strictly better than no change.
                best_static = max(base for base, _ in scores)
                chosen = next(actual for base, actual in scores if base == best_static) if best_static > 0 else 0
                optimal = max([0] + [actual for _, actual in scores])
                penalty_gaps[optimal - chosen] += 1
                totals["networks"] += 1
                totals["two_vehicle_reassignments"] += len(scores)
                totals["networks_with_strictly_beneficial_exchange"] += (optimal > 0)
                totals["networks_with_strictly_beneficial_exchange_selected_at_original"] += (chosen > 0)
    return {"scope": "One equal-unit exchange now; three integer-quantized EVs, all eligible for the present exchange. Future flow constraints only. No cost or price model.",
            "counts": dict(totals), "score_at_original_to_exact": {f"{base} to {true}": n for (base,true),n in sorted(matrix.items())},
            "regret_in_units_by_network": dict(sorted(penalty_gaps.items())),
            "first_score_mismatch": first_mismatch}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path)
    out = parser.parse_args().json
    result = json.dumps(run(), indent=2)
    if out:
        out.write_text(result + "\n", encoding="utf-8")
    print(result)
