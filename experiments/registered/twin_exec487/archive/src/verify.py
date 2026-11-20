"""Compare independent experiment replays with the reported reference measurements."""
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "results"
REPLAYED = ROOT / "replayed"


def compare_values(expected, actual, location):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), location
        for key, value in expected.items():
            compare_values(value, actual[key], f"{location}/{key}")
    elif isinstance(expected, list):
        assert len(actual) == len(expected), location
        for index, (a, b) in enumerate(zip(expected, actual)):
            compare_values(a, b, f"{location}/{index}")
    elif isinstance(expected, float):
        np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5, err_msg=location)
    else:
        assert expected == actual, location


def compare_json(name):
    expected = json.loads((REFERENCE / name).read_text())
    actual = json.loads((REPLAYED / name).read_text())
    compare_values(expected, actual, name)


def compare_arrays(reference, replay, exact=False):
    with np.load(reference) as original, np.load(replay) as rebuilt:
        assert set(original.files) == set(rebuilt.files), reference.name
        for key in original.files:
            if exact or not np.issubdtype(original[key].dtype, np.floating):
                np.testing.assert_array_equal(rebuilt[key], original[key], err_msg=key)
            else:
                np.testing.assert_allclose(rebuilt[key], original[key], atol=1e-6, rtol=1e-5, err_msg=key)


def check_field_contrast():
    with np.load(ROOT / "data" / "archive_steps.npz") as examples:
        test = examples["period"] == max(examples["period"])
        actual = examples["y"][test]
        sessions = examples["trace"][test]
        weeks = examples["week"][test]
    with np.load(REPLAYED / "factual_predictions.npz") as predictions:
        names = predictions["names"].tolist()
        physical = predictions["pred"][names.index("physical"), test]
        directional = predictions["pred"][names.index("dual_abc"), test]
    gain = (np.abs(actual - physical) - np.abs(actual - directional)).mean(axis=1)
    ids = np.unique(sessions)
    per_session = np.array([gain[sessions == s].mean() for s in ids])
    session_weeks = [weeks[sessions == s][0] for s in ids]
    unique_weeks, index = np.unique(session_weeks, return_inverse=True)
    count = len(unique_weeks)
    bootstrap = np.random.default_rng(93482).multinomial(count, np.full(count, 1 / count), 10_000)
    replicate = (bootstrap @ np.bincount(index, weights=per_session)) / (bootstrap @ np.bincount(index))
    summary = [per_session.mean(), *np.quantile(replicate, [.025, .975])]
    np.testing.assert_allclose(summary, [.012836892, -.09031282, .14713215], atol=1e-5, rtol=1e-5)
    assert (len(ids), count, (per_session > 0).sum(), (per_session < 0).sum()) == (13, 10, 5, 8)
    return summary


if __name__ == "__main__":
    for filename in ("plant.json", "pulse.json", "acquire.json", "neural.json"):
        compare_json(filename)
    compare_arrays(REFERENCE / "factual_predictions.npz", REPLAYED / "factual_predictions.npz")
    if (REPLAYED / "archive_counts.json").exists():
        compare_json("archive_counts.json")
        compare_arrays(ROOT / "data" / "archive_steps.npz", REPLAYED / "archive_steps.npz", exact=True)
    gain, lower, upper = check_field_contrast()
    print(f"Four experiment families reproduced. Field MAE gain: {gain:.5f} A, 95% interval [{lower:.5f}, {upper:.5f}].")
