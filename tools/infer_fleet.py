"""Run the registered controllers on one paired fleet panel, without fitting."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile

import numpy as np

import verify_fleet as replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("regime", type=int, choices=(0, 1))
    parser.add_argument("--panel", type=int, default=0)
    parser.add_argument("--controllers", type=Path, help="Directory with the downloaded controller files")
    args = parser.parse_args()
    reg = args.regime
    if not 0 <= args.panel < replay.PANEL_COUNTS[reg]:
        parser.error("panel index outside the registered range")
    reference = replay.DATA
    name = f"controllers_{reg}.npz"
    if args.controllers:
        if hashlib.sha256((args.controllers / name).read_bytes()).digest() != hashlib.sha256(
            (reference / name).read_bytes()
        ).digest():
            parser.error("the downloaded controller does not match this checkout")
        replay.DATA = args.controllers
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "integrated.so"
        src = replay.SOURCE
        subprocess.run(["g++", "-std=c++17", "-O3", "-shared", "-fPIC", "-I",
                        str(src.parent / "archive/src"), str(src / "integrated_cpp.cc"),
                        "-o", str(lib)], check=True)
        replay.initialize(reg, lib)
        _, prediction = replay.run_panel(args.panel)
        with np.load(reference / f"reference_{reg}.npz", allow_pickle=False) as saved:
            expected = np.array([saved[key][args.panel] for key in replay.POLICIES])
        np.testing.assert_allclose(prediction, expected, rtol=0, atol=1e-5, equal_nan=False)
        for name, kwh in zip(replay.POLICIES, prediction):
            print(f"{name}: {kwh:.8f} kWh unmet per session")


if __name__ == "__main__":
    main()
