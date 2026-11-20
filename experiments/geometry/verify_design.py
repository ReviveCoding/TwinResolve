"""Check directional charging-loss labels and re-examine measured pilot steps.

Use --archive with the previous TwinResolve_Solution_Experiments.zip to run the
second check. Only previously frozen event IDs are used in that analysis.
"""
import argparse
from collections import Counter, deque
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from itertools import combinations, product
import json
from pathlib import Path
from zipfile import ZipFile


@lru_cache(maxsize=None)
def best_delivery(deadlines, capacities, debt, slot=0):
    """Independent optimum by enumerating feasible integer dispatches."""
    if slot == len(capacities) or sum(debt) == 0:
        return 0
    eligible = [i for i, d in enumerate(debt) if d > 0 and slot < deadlines[i]]
    best = 0
    for size in range(min(len(eligible), capacities[slot]) + 1):
        for chosen in combinations(eligible, size):
            rest = list(debt)
            for i in chosen:
                rest[i] -= 1
            best = max(best, size + best_delivery(deadlines, capacities, tuple(rest), slot + 1))
    return best


def lost(deadlines, capacities, debt):
    return sum(debt) - best_delivery(deadlines, capacities, debt)


def reachable(graph, start, reverse=False):
    seen = {start}
    queue = deque([start])
    while queue:
        u = queue.popleft()
        for v in range(len(graph)):
            capacity = graph[v][u] if reverse else graph[u][v]
            if v not in seen and capacity > 0:
                seen.add(v)
                queue.append(v)
    return seen


def exact_flow(deadlines, capacities, debt):
    n, steps = len(debt), len(capacities)
    sink = n + steps + 1
    graph = [[0] * (sink + 1) for _ in range(sink + 1)]
    for i in range(n):
        graph[0][1 + i] = debt[i]
        for t in range(deadlines[i]):
            graph[1 + i][1 + n + t] = 1
    for t, capacity in enumerate(capacities):
        graph[1 + n + t][sink] = capacity
    sent = 0
    while True:
        parent = {0: None}
        todo = deque([0])
        while todo and sink not in parent:
            u = todo.popleft()
            for v, cap in enumerate(graph[u]):
                if cap > 0 and v not in parent:
                    parent[v] = u
                    todo.append(v)
        if sink not in parent:
            break
        v = sink
        edges = []
        while v:
            u = parent[v]
            edges.append((u, v))
            v = u
        amount = min(graph[u][v] for u, v in edges)
        for u, v in edges:
            graph[u][v] -= amount
            graph[v][u] += amount
        sent += amount
    smallest = reachable(graph, 0)
    to_sink = reachable(graph, sink, reverse=True)
    return sent, [1 + i in smallest for i in range(n)], [1 + i not in to_sink for i in range(n)]


def cut_score(group, deadlines, capacities, debt):
    load = sum(debt[i] for i in group)
    available = sum(min(cap, sum(t < deadlines[i] for i in group)) for t, cap in enumerate(capacities))
    return load - available


def geometry():
    n = 3
    groups = [s for k in range(n + 1) for s in combinations(range(n), k)]
    cases = unequal_cases = finite_tests = 0
    counts = Counter()
    for deadlines in product((1, 2, 3), repeat=n):
        for capacities in product((1, 2), repeat=3):
            for debt in product((1, 2, 3), repeat=n):
                cases += 1
                h = lost(deadlines, capacities, debt)
                sent, all_cuts, any_cut = exact_flow(deadlines, capacities, debt)
                scores = [cut_score(s, deadlines, capacities, debt) for s in groups]
                best_score = max(scores)
                winners = [s for s, v in zip(groups, scores) if v == best_score]
                assert h == best_score == sum(debt) - sent
                unequal = False
                for i in range(n):
                    less, more = list(debt), list(debt)
                    less[i] -= 1
                    more[i] += 1
                    recover = h - lost(deadlines, capacities, tuple(less))
                    postpone = lost(deadlines, capacities, tuple(more)) - h
                    assert recover == int(all(i in s for s in winners)) == int(all_cuts[i])
                    assert postpone == int(any(i in s for s in winners)) == int(any_cut[i])
                    assert 0 <= recover <= postpone <= 1
                    counts[f"restore_{recover}_postpone_{postpone}"] += 1
                    finite_tests += 1
                    unequal |= recover != postpone
                unequal_cases += int(unequal)
    deadlines, capacities, debt = (1, 2), (1, 1), (2, 1)
    example = {str(d): lost(deadlines, capacities, d) for d in [(2, 1), (1, 1), (3, 1), (2, 0), (2, 2)]}
    return {"networks": cases, "vehicle_cases": finite_tests, "distinct_directions_by_vehicle": dict(sorted(counts.items())),
            "networks_with_a_directional_difference": unequal_cases, "example_unrecoverable": example}


def archive_observations(archive_path):
    import numpy as np
    import pandas as pd

    with archive_path.open("rb") as source:
        digest = sha256(source.read()).hexdigest()
    prefix = "TwinResolve_Solutions/"
    observed = []
    with ZipFile(archive_path) as z:
        events = pd.read_csv(BytesIO(z.read(prefix + "data/pilot_events.csv")), dtype={"trace": str})
        upward = events[(events.site == "caltech") & (events.direction == "up")].copy()
        for trace, group in upward.groupby("trace"):
            f = pd.read_csv(BytesIO(z.read(prefix + "inputs/prior/inputs/traces/" + trace + ".gz")), compression="gzip")
            ts = pd.to_datetime(f.iloc[:, 0], format="mixed", utc=True, errors="coerce")
            f = f.assign(timestamp=ts).dropna(subset=["timestamp"]).sort_values("timestamp").drop_duplicates("timestamp", keep="last")
            pilot = f["Actual Pilot (A)"].to_numpy(float)
            current = f["Charging Current (A)"].to_numpy(float)
            valid = np.isfinite(pilot) & np.isfinite(current) & (pilot >= 0) & (pilot <= 100) & (current >= 0) & (current <= 100)
            seconds = (f.timestamp - f.timestamp.min()).dt.total_seconds().to_numpy()[valid]
            pilot, current = pilot[valid], current[valid]
            for e in group.itertuples():
                i = int(e.sequence)
                before = pilot[i - 1]
                assert abs(pilot[i] - e.pilot) < 1e-6 and abs(pilot[i] - before - e.step_amp) < 1e-6
                if before < 6:
                    continue
                stop = np.searchsorted(seconds, seconds[i] + e.observed_seconds, side="right")
                readings = current[i:stop]
                assert len(readings) >= 3
                above = readings > before + 2
                observed.append({"trace": trace, "period": e.period[:4], "gap": abs(e.prior_amp - before),
                                 "rose": bool(np.any(above[:-1] & above[1:]))})
    d = pd.DataFrame(observed)
    check = {}
    for tol in (.5, 1., 2.):
        chosen = d[d.gap <= tol]
        groups = [("combined", chosen), *chosen.groupby("period")]
        check[str(tol)] = {str(year): {"events": len(g), "rose": int(g.rose.sum()), "traces": g.trace.nunique(),
                                       "traces_with_rise": g.loc[g.rose, "trace"].nunique()} for year, g in groups}
    return {"archive_sha256": digest, "previous_caltech_events": int((events.site == "caltech").sum()),
            "previous_upward_events": len(upward), "median_pre_step_current_within_amps": check}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path)
    p.add_argument("--json", type=Path)
    args = p.parse_args()
    result = {"exhaustive_geometry": geometry()}
    if args.archive:
        result["observed_pilot_steps"] = archive_observations(args.archive)
    serialized = json.dumps(result, indent=2, ensure_ascii=False)
    if args.json:
        args.json.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
