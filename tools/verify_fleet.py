"""Regenerate the registered held-out fleets and compare each panel for three controllers."""
import argparse
import ctypes
import hashlib
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REGISTERED = ROOT / "experiments/registered"
SOURCE = REGISTERED / "twin_exec487/src"
DATA = ROOT / "evidence/fleet"
sys.path.insert(0, str(SOURCE))
import cohort
import native
from policy_config import policy_info

POLICIES = ("H0735", "P0M", "FULLintegrated")
PANEL_COUNTS = (3212, 3927)


def initialize(regime, library):
    global reg, starts, params, configs, engine
    reg = regime
    cohort.bank.load_calibration(cohort.LEG / "input/calibration.csv")
    starts = cohort.offer_starts(3, reg, PANEL_COUNTS[reg])
    with np.load(DATA / f"controllers_{reg}.npz") as archive:
        params = {k: archive[k] for k in archive}
    native.lib(library)
    engine = ctypes.CDLL(str(library))
    weights = params["weights"]
    weights[0, 80:82] = params["margin"]
    tables = (params["lut"], native.scenario_ratios(params["training_days"]),
              weights, params["center"], params["scale"])
    native.load(*(np.ascontiguousarray(arr, dtype="d") for arr in tables))
    for name, key in (("set_five_min_margin", "five_min_margin"), ("set_network", "network")):
        function = getattr(engine, name)
        function.argtypes = [native.fp]
        function.restype = None
        function(np.ascontiguousarray(params[key], dtype="d"))
    engine.clear_cache.argtypes = []
    engine.clear_cache.restype = None
    full = list(policy_info("FULL"))
    full[4], full[6] = 31, "integrated"
    configs = (policy_info("H0735"), policy_info("P0M"), full)


def run_panel(panel):
    days = cohort.heldout_days(reg, panel)
    means = np.zeros(len(POLICIES))
    for j, k in np.ndindex(8, 2):
        engine.clear_cache()
        seed = (panel * 8 + j) * 2 + k + reg * 530739
        for i, (mode, neural, horizon, cadence, rule, budget, par, threshold, cost) in enumerate(configs):
            values, _ = native.run(days[j, k], params[par][panel, j], starts[panel, j, k],
                                   mode, 0, neural, horizon, cadence, cost, seed, rule, budget, threshold)
            if values[4] != 0 or not np.isclose(values[0], values[6:].mean(), atol=1e-8, rtol=0):
                raise ValueError(f"Invalid dispatch at regime={reg}, panel={panel}, policy={POLICIES[i]}")
            means[i] += values[0] / 16
    return days, means


def verify(regime, workers):
    count = PANEL_COUNTS[regime]
    with tempfile.TemporaryDirectory() as tmp, np.load(DATA / f"reference_{regime}.npz") as reference:
        library = Path(tmp) / "integrated.so"
        subprocess.run(["g++", "-std=c++17", "-O3", "-shared", "-fPIC", "-I", str(SOURCE.parent / "archive/src"),
                        str(SOURCE / "integrated_cpp.cc"), "-o", str(library)], check=True)
        expected = np.column_stack([reference[name] for name in POLICIES])
        if expected.shape != (count, len(POLICIES)):
            raise ValueError("Incomplete panel reference")
        digest = hashlib.sha256()
        exact_fields = hashlib.sha256()
        max_demand_ulps = 0
        reference_demand = reference["demand_kwh"] if regime == 1 else None
        if reference_demand is not None and reference_demand.shape != (count, 8, 2, 8):
            raise ValueError("Incomplete stress demand reference")
        totals, max_error = np.zeros(3), np.zeros(3)
        # Ordered results preserve the byte order in the original cohort archive.
        initialize(regime, library)
        with multiprocessing.get_context("fork").Pool(workers) as pool:
            for panel, (days, means) in enumerate(pool.imap(run_panel, range(count), chunksize=4)):
                digest.update(days.tobytes())
                if reference_demand is not None:
                    exact_fields.update(np.delete(days, 3, axis=-1).tobytes())
                    demand = days[..., 3]
                    original = reference_demand[panel]
                    # Both arrays are positive IEEE float64 kWh. Adjacent bit patterns are one ULP apart.
                    if not np.all(np.isfinite(demand) & (demand > 0)):
                        raise ValueError(f"Invalid stress demand in panel {panel}")
                    error = int(np.abs(demand.view(np.int64) - original.view(np.int64)).max())
                    if error > 4:
                        raise ValueError(f"Stress demand differs by {error} ULPs at panel {panel}")
                    max_demand_ulps = max(max_demand_ulps, error)
                np.testing.assert_allclose(means, expected[panel], rtol=0, atol=1e-5,
                                           err_msg=f"regime={regime}, panel={panel}, policies={POLICIES}")
                totals += means
                max_error = np.maximum(max_error, abs(means - expected[panel]))
                if (panel + 1) % 500 == 0:
                    print(f"Verified {panel + 1}/{count} panels", flush=True)
        byte_exact = digest.hexdigest() == reference["day_sha256"].item()
        if reference_demand is None and not byte_exact:
            raise ValueError("Confirmation cohort SHA-256 differs from the archived cohort")
        if reference_demand is not None:
            if exact_fields.hexdigest() != reference["other_fields_sha256"].item():
                raise ValueError("A stress input other than demand differs from the archived cohort")
            print(f"Stress demand max difference: {max_demand_ulps} ULPs; all other fields byte-exact.")
        print(f"Verified {count} panels and {count * 128:,} vehicle sessions. Full input byte match: {byte_exact}")
        for i, name in enumerate(POLICIES):
            print(f"{name}: mean shortfall {totals[i]/count:.6f} kWh, max panel error {max_error[i]:.3g} kWh")
        for i in (0, 1):
            print(f"{POLICIES[i]} minus FULLintegrated: {(totals[i]-totals[2])/count:.6f} kWh")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("regime", type=int, choices=(0, 1))
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    verify(args.regime, args.workers)
