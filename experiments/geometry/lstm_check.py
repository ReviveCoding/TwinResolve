"""Small CPU LSTM comparison for pilot-censored acceptance. Uses NumPy only."""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SPEC = json.loads((ROOT / "lstm_protocol.json").read_text())
LEVELS = np.asarray(SPEC["classes_amp"])


def generate(split):
    rng = np.random.default_rng(SPEC["simulation_seeds"][split])
    n = SPEC["sample_sizes"][split]
    length = SPEC["history_length"]
    true = rng.choice(len(LEVELS), n, p=SPEC["class_probabilities"])
    pilots = rng.choice(LEVELS, (n, length), p=SPEC["history_pilot_probabilities"][split])
    actual = np.minimum(LEVELS[true, None], pilots)
    features = np.stack([pilots / 32.0, actual / 32.0, actual == pilots], axis=-1).astype(float)
    label_pilot = rng.choice(LEVELS, n, p=SPEC["training_label_pilot_probabilities"])
    label_current = np.minimum(LEVELS[true], label_pilot)
    exact_mask = LEVELS[None, :] == label_current[:, None]
    censored_mask = np.minimum(LEVELS[None, :], label_pilot[:, None]) == label_current[:, None]
    history_mask = (np.minimum(LEVELS[None, None, :], pilots[:, :, None]) == actual[:, :, None]).all(axis=1)
    assert np.all(history_mask[np.arange(n), true] & censored_mask[np.arange(n), true])
    return features, exact_mask, censored_mask, history_mask, true


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -45, 45)))


def weights(seed, hidden):
    rng = np.random.default_rng(seed)
    return {"gates": rng.normal(0, 1 / np.sqrt(hidden + 3), (hidden + 3, 4 * hidden)),
            "bias": np.r_[np.zeros(hidden), np.ones(hidden), np.zeros(2 * hidden)],
            "output": rng.normal(0, 1 / np.sqrt(hidden), (hidden, len(LEVELS))),
            "offset": np.zeros(len(LEVELS))}


def probabilities(x, p):
    batch, steps, _ = x.shape
    hidden = p["output"].shape[0]
    h = np.zeros((batch, hidden))
    c = np.zeros_like(h)
    trace = []
    for t in range(steps):
        joined = np.column_stack([x[:, t], h])
        raw = np.split(joined @ p["gates"] + p["bias"], 4, axis=1)
        i, f, o, g = sigmoid(raw[0]), sigmoid(raw[1]), sigmoid(raw[2]), np.tanh(raw[3])
        next_c = f * c + i * g
        h = o * np.tanh(next_c)
        trace.append((joined, i, f, o, g, c, next_c))
        c = next_c
    logits = h @ p["output"] + p["offset"]
    unscaled = np.exp(logits - logits.max(axis=1, keepdims=True))
    return unscaled / unscaled.sum(axis=1, keepdims=True), h, trace


def loss_and_grad(x, support, p):
    probs, h, trace = probabilities(x, p)
    mass = np.clip((probs * support).sum(axis=1, keepdims=True), 1e-15, 1)
    loss = -np.log(mass).mean()
    dlogits = (probs - probs * support / mass) / len(x)
    grad = {name: np.zeros_like(value) for name, value in p.items()}
    grad["output"] = h.T @ dlogits
    grad["offset"] = dlogits.sum(axis=0)
    dh = dlogits @ p["output"].T
    dc = np.zeros_like(h)
    for joined, i, f, o, g, prev_c, c in reversed(trace):
        tanh_c = np.tanh(c)
        dc = dc + dh * o * (1 - tanh_c ** 2)
        da = np.column_stack([dc * g * i * (1 - i), dc * prev_c * f * (1 - f),
                              dh * tanh_c * o * (1 - o), dc * i * (1 - g ** 2)])
        grad["gates"] += joined.T @ da
        grad["bias"] += da.sum(axis=0)
        dc = dc * f
        dh = (da @ p["gates"].T)[:, x.shape[-1]:]
    return float(loss), grad


def gradient_check(x, masks):
    p = weights(731, 4)
    for support in masks:
        _, grads = loss_and_grad(x, support, p)
        for name, idx in [("gates", (1, 10)), ("gates", (5, 7)), ("bias", (2,)), ("output", (0, 2)), ("offset", (3,))]:
            saved = p[name][idx]
            p[name][idx] = saved + 1e-5
            plus = loss_and_grad(x, support, p)[0]
            p[name][idx] = saved - 1e-5
            minus = loss_and_grad(x, support, p)[0]
            p[name][idx] = saved
            np.testing.assert_allclose((plus - minus) / 2e-5, grads[name][idx], atol=1e-7, rtol=1e-5)


def fit(x, support, seed):
    cfg = SPEC["lstm"]
    p = weights(seed, cfg["hidden"])
    rng = np.random.default_rng(seed + 311)
    mov = {k: np.zeros_like(v) for k, v in p.items()}
    sq = {k: np.zeros_like(v) for k, v in p.items()}
    step = 0
    for _ in range(cfg["epochs"]):
        order = rng.permutation(len(x))
        for start in range(0, len(x), cfg["batch"]):
            ids = order[start:start + cfg["batch"]]
            _, grad = loss_and_grad(x[ids], support[ids], p)
            step += 1
            for k in p:
                mov[k] = .9 * mov[k] + .1 * grad[k]
                sq[k] = .999 * sq[k] + .001 * grad[k] ** 2
                m = mov[k] / (1 - .9 ** step)
                v = sq[k] / (1 - .999 ** step)
                p[k] -= cfg["learning_rate"] * m / (np.sqrt(v) + 1e-8)
    return p


def estimate_prior(support):
    prior = np.full(support.shape[1], 1 / support.shape[1])
    for _ in range(1000):
        posterior = prior * support
        new = (posterior / posterior.sum(axis=1, keepdims=True)).mean(axis=0)
        if np.max(np.abs(new - prior)) < 1e-11:
            return new
        prior = new
    raise RuntimeError("EM failed to converge")


def metrics(p, true):
    return {"nll": float(-np.log(np.maximum(p[np.arange(len(true)), true], 1e-15)).mean()),
            "mae_amps": float(np.mean(np.abs(p @ LEVELS - LEVELS[true])))}


def main(out):
    x, exact, censored, _, _ = generate("train")
    gradient_check(x[:13], [exact[:13], censored[:13]])
    test = {name: generate(name) for name in ("normal", "low_pilot")}
    prior = estimate_prior(censored)
    rows = []
    for name, (xt, _, _, history, true) in test.items():
        p = prior * history
        rows.append({"split": name, "arm": "static_censored_em", "seed": None,
                     **metrics(p / p.sum(axis=1, keepdims=True), true)})
    for seed in SPEC["model_seeds"]:
        for arm, support in [("lstm_point", exact), ("lstm_censored", censored)]:
            p = fit(x, support, seed)
            for name, (xt, _, _, _, true) in test.items():
                rows.append({"split": name, "arm": arm, "seed": seed, **metrics(probabilities(xt, p)[0], true)})
    summary = {}
    for name in test:
        summary[name] = {}
        for arm in ("static_censored_em", "lstm_point", "lstm_censored"):
            scores = [r for r in rows if r["arm"] == arm and r["split"] == name]
            summary[name][arm] = {m: float(np.mean([r[m] for r in scores])) for m in ("mae_amps", "nll")}
    report = {"finite_difference_gradient_check": "passed", "estimated_prior": prior.tolist(),
              "parameter_count": sum(v.size for v in weights(0, SPEC["lstm"]["hidden"]).values()),
              "seed_metrics": rows, "summary": summary}
    if out:
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path)
    main(parser.parse_args().json)
