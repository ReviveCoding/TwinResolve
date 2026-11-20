"""Forward-only replay of the locked policy on deduplicated public charging sessions."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from field_confirm import decision, locked_models, summarize_days
from run_config import DATA, OUT
from trees import CONTROL, metrics
import engine as engine
import kernel

MIX = [(0, "h4_price"), (0, "h6_price"), (1, "h6_price")]


def initial(data, i):
    n = int(data["n"][i])
    xs = engine.design(data["fleets"][i, :n], int(data["dow"][i]))
    pars = data["theta"][i]
    zeros = np.zeros((int(xs[:, 1].max() - xs[:, 0].min()), 8))
    _, ref, *_ = engine.run(xs, kernel.spec(pars[0], "n4"), 4, zeros, zeros, limit=0)
    index, rule = MIX[int(data["meta"][i, 4])]
    horizon = kernel.RULES[rule][0]
    cmd = kernel.spec(pars[index], rule)
    o, route, *_ = engine.run(xs, cmd, horizon, zeros, zeros, limit=0)
    base = metrics(o, n).astype("f")
    context = (xs, cmd, horizon, ref, route)
    return n, base, context


def decision_states(contexts, paths):
    states, actions = [], []
    for args, path in zip(contexts, paths):
        _, _, state, moves, _ = engine.run(*args, acts=path, limit=2, gap=6)
        states.append(state)
        actions.append(moves)
    return np.asarray(states, dtype="f"), np.asarray(actions, dtype="b")


def replay(worlds, ids, models, th):
    firsts, seconds, references, results = [], [], [], []
    for offset in range(0, len(ids), 192):
        index = ids[offset:offset + 192]
        original = [initial(worlds, i) for i in index]
        n, base, ctx = zip(*original)
        s, m = decision_states(ctx, [()] * len(ctx))
        first = decision(s, m, models, th)
        s, m = decision_states(ctx, [(a,) for a in first])
        second = decision(s, m, models, th)
        chosen = [metrics(engine.run(*args, acts=(a, b), limit=2, gap=6)[0], count)
                  for args, a, b, count in zip(ctx, first, second, n)]
        firsts.extend(first)
        seconds.extend(second)
        references.extend(base)
        results.extend(chosen)
        if offset and offset % 2880 == 0:
            print("processed", offset, "of", len(ids), flush=True)
    return np.asarray(firsts), np.asarray(seconds), np.asarray(references, dtype="f"), np.asarray(results, dtype="f")


def load_npz(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def main():
    engine.init()
    models, th = locked_models()
    calibration = load_npz(DATA / "boulder_worlds.npz")
    ids = np.random.default_rng(20261120).choice(len(calibration["n"]), 96, replace=False)
    first, second, baselines, estimated = replay(calibration, ids, models, th)
    with np.load(DATA / "boulder_tree.npz") as z:
        expected = z["leaf"][ids, first, second]
        np.testing.assert_array_equal(baselines, z["controls"][ids, CONTROL.index("mix_draw")])
        np.testing.assert_array_equal(estimated, expected)
    old = pd.read_csv(OUT / "verified_boulder_days.csv.gz").iloc[ids]
    np.testing.assert_array_equal(first, old["first"])
    np.testing.assert_array_equal(second, old["second"])
    print("Validated both actions and all outcomes on 96 archived scenarios.", flush=True)
    split = "boulder_clean"
    worlds = load_npz(DATA / f"{split}_worlds.npz")
    first, second, baselines, results = replay(worlds, np.arange(len(worlds["n"])), models, th)
    keys = pd.read_csv(DATA / f"{split}_keys.csv", keep_default_na=False)
    np.savez_compressed(OUT / "verified_boulder_clean_outcomes.npz", base=baselines, candidate=results,
                        first=first, second=second, n=worlds["n"])
    summarize_days(split, keys, worlds["n"], first, second, baselines, results)


if __name__ == "__main__":
    main()
