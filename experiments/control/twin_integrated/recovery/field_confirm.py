"""Apply the locked ensemble in chunks to the original public-session replay trees."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from actions import Head, inputs_for, observer_for, predict, torch
from evaluate import cert
from geometry import geom
from run_config import CFG, DATA, OUT, W
from trees import CONTROL


def ordered_moves(moves):
    take = np.full((*moves.shape[:2], 4), 8, np.int32)
    sign = np.zeros_like(take)
    for j, a in np.argwhere(np.any(moves != 0, axis=-1)):
        seq = np.r_[np.flatnonzero(moves[j, a] > 0), np.flatnonzero(moves[j, a] < 0)]
        if seq.size > take.shape[2]:
            raise ValueError("Action exceeds the trained exchange size")
        take[j, a, :len(seq)] = seq
        sign[j, a, :len(seq)] = moves[j, a, seq]
    return take, sign


def decision(states, moves, models, threshold):
    lab, cuts, debt = geom(states, moves)
    who, sign = ordered_moves(moves)
    scores, restores, defers = [], [], []
    for obs, head in models:
        inputs = inputs_for(states, moves, debt, who, sign, obs, 1)
        score, r, a, _ = predict(head, inputs)
        scores.append(score)
        restores.append(r)
        defers.append(a)
    valid, _, _, _ = cert(states, moves, lab, cuts, debt, np.mean(restores, 0), np.mean(defers, 0))
    score = np.mean(scores, 0)
    score[~valid] = -1e12
    score[:, 1:] -= threshold
    return np.argmax(score, axis=1)


def rollout(data, models, threshold):
    state, move = data["s"], data["d"]
    first, second = np.zeros(len(state), int), np.zeros(len(state), int)
    for offset in range(0, len(state), 256):
        idx = np.arange(offset, min(len(state), offset + 256))
        first[idx] = decision(state[idx, 0], move[idx, 0], models, threshold)
        second[idx] = decision(state[idx, 1 + first[idx]], move[idx, 1 + first[idx]], models, threshold)
    return first, second


def effects(day, seed):
    n = day["n"].to_numpy()
    cols = ["unmet", "cost", "harm_pct"]
    totals = day[cols].multiply(n, axis=0).assign(week=day.week, n=n).groupby("week").sum()
    g = len(totals)
    weights = np.random.default_rng(seed).multinomial(g, np.full(g, 1/g), size=10000)
    draws = (weights @ totals[cols].to_numpy()) / (weights @ totals.n.to_numpy())[:, None]
    central = totals[cols].sum().to_numpy() / n.sum()
    return np.stack([central, *np.quantile(draws, [.025, .975], axis=0)], axis=1)


def run(split, models, threshold):
    data = dict(np.load(DATA / (split + "_tree.npz")))
    first, second = rollout(data, models, threshold)
    if split in ("confirmation", "stress"):
        previous = np.load(OUT / ("verified_" + split + "_choices.npz"))
        np.testing.assert_array_equal(first, previous["first"])
        np.testing.assert_array_equal(second, previous["second"])
        return
    keys = pd.read_csv(DATA / (split + "_keys.csv"), keep_default_na=False)
    base = data["controls"][:, CONTROL.index("mix_draw")]
    np.testing.assert_array_equal(base, data["leaf"][:, 0, 0])
    selected = data["leaf"][np.arange(len(first)), first, second]
    summarize_days(split, keys, data["n"], first, second, base, selected)


def summarize_days(split, keys, n, first, second, base, selected):
    assert np.all(selected[:, 3] == 0)
    active = np.arange(8)[None, :] < n[:, None]
    gap = np.where(active, base[:, 4:] - selected[:, 4:], 0.)
    keys["unmet"] = selected[:, 0] - base[:, 0]
    keys["cost"] = selected[:, 1] - base[:, 1]
    keys["harm_pct"] = 100 * ((gap > .10) & active).sum(1) / n
    keys["base_unmet"] = base[:, 0]
    keys["candidate_unmet"] = selected[:, 0]
    keys["first"] = first
    keys["second"] = second
    keys.to_csv(OUT / ("verified_" + split + "_days.csv.gz"), index=False)
    rows = []
    for i, (groups, g) in enumerate(keys.groupby(["site", "target", "lag"], sort=True)):
        est = effects(g, CFG["namespace"] + i)
        for metric, (delta, low, high) in zip(["unmet", "cost", "harm_pct"], est):
            rows.append([*groups, len(g), int(g.n.sum()), g.week.nunique(), metric, delta, low, high])
    cols = ["site", "target", "lag", "site_days", "sessions", "weeks", "metric", "delta", "lo95", "hi95"]
    out = pd.DataFrame(rows, columns=cols)
    out.to_csv(OUT / ("verified_" + split + "_paired.csv"), index=False)
    print(split, len(keys), out[out.metric == "unmet"].to_string(index=False), flush=True)


def locked_models():
    models = []
    for seed in CFG["model_seeds"]:
        head = Head(1, 1, "main")
        head.load_state_dict(torch.load(W / f"main_1111_{seed}.head", weights_only=True))
        models.append((observer_for(1, 1, seed, "main"), head.eval()))
    th = json.loads((OUT / "lock.json").read_text())["threshold"]
    return models, th


if __name__ == "__main__":
    models, th = locked_models()
    for split in sys.argv[1:]:
        run(split, models, th)
