"""Replay fixed synthetic cases under four actuator laws and calculate panel-level intervals."""
from pathlib import Path
import ctypes
import multiprocessing as mp
import json
import subprocess
import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
REPLAYED = ROOT / "replayed"
REPLAYED.mkdir(exist_ok=True)
CASES = None
SOLVER = None
ARRAY = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
INTEGERS = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
INT = ctypes.c_int

def initialize():
    global SOLVER
    library = ctypes.CDLL(str(REPLAYED / "plant.so"))
    SOLVER = library.replay_sensitivity
    SOLVER.argtypes = [ARRAY, INT, ARRAY, INT, ARRAY, INT, INT, INT, ctypes.c_double, INTEGERS, INT]
    SOLVER.restype = None

def replay_day(index):
    day, base, fixed, first = (CASES[key][index] for key in ("day", "base_par", "fixed_par", "start"))
    results = np.empty((4, 4, 14))
    record = np.zeros(6, dtype=np.int32)
    # Four arms in every physical model use the same fleet and tariff.
    policies = [(fixed, 0, 0, 0.), (base, 0, 0, 0.), (base, 2, 4, .075), (base, 2, 1, .075)]
    for dynamics in range(4):
        for policy, (parameters, rule, budget, threshold) in enumerate(policies):
            SOLVER(day, 8, parameters, 1, results[dynamics, policy], int(first), rule, budget, threshold, record, dynamics)
    return results

def summarize(outcomes):
    panels = len(outcomes)
    weights = np.random.default_rng(131559).multinomial(panels, np.ones(panels) / panels, 4000) / panels
    summary = {}
    for law in range(4):
        fixed, mixture, four, single = (outcomes[:, :, law, p] for p in range(4))
        gain = (fixed[..., 0] - four[..., 0]).mean(axis=1)
        local_gain = (mixture[..., 0] - four[..., 0]).mean(axis=1)
        if law == 0:
            original_gain, original_local = gain.copy(), local_gain.copy()
        fields = {
            "gain": gain, "local": local_gain, "cost": (four[..., 1] - fixed[..., 1]).mean(axis=1),
            "harm": (four[..., 6:] - mixture[..., 6:] > .1).mean(axis=(1, 2)),
            "gain_change": gain - original_gain, "local_change": local_gain - original_local,
            "local_once_to_four": (single[..., 0] - four[..., 0]).mean(axis=1),
        }
        summary[str(law)] = {name: [float(v.mean()), *np.quantile(weights @ v, [.025, .975]).tolist()] for name, v in fields.items()}
    return summary

def main():
    global CASES
    subprocess.run(["g++", "-O3", "-std=c++17", "-fPIC", "-shared", str(SRC / "plant.cpp"), "-o", str(REPLAYED / "plant.so")], check=True)
    output = {}
    for regime in ("testN", "testS"):
        with np.load(ROOT / "data" / ("fleet_" + regime + ".npz")) as stored:
            CASES = {name: stored[name] for name in stored.files}
        panel_count = int(CASES['panels'])
        with mp.get_context("fork").Pool(4, initializer=initialize) as pool:
            days = pool.map(replay_day, range(len(CASES['day'])), chunksize=32)
        values = np.stack(days).reshape(panel_count, 16, 4, 4, 14)
        assert not values[..., 4].any()
        np.testing.assert_allclose(values[..., 0], values[..., 6:].mean(-1), atol=1.e-11)
        output[regime] = summarize(values)
    (REPLAYED / "plant.json").write_text(json.dumps(output, indent=2))

if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
