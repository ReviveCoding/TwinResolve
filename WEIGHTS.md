# TwinResolve fleet controller weights

Run the fixed, six-hour physics and integrated controllers on one held-out panel using the frozen confirmation and stress parameters.

## Files and integrity

`controllers_0.npz` and `controllers_1.npz` are byte-identical to the frozen parameter packs used in the repository's fleet checks. They include network parameters, lookup tables, normalization statistics, simulation calibration values and panel-specific coefficients. The scorer rejects a mismatched pack. The field regression and intervention studies use separate models.

Download [twinresolve-fleet-weights-v1.zip](https://github.com/ReviveCoding/TwinResolve/releases/download/fleet-weights-v1/twinresolve-fleet-weights-v1.zip) and [SHA256SUMS](https://github.com/ReviveCoding/TwinResolve/releases/download/fleet-weights-v1/SHA256SUMS) to a separate directory. From a clean checkout of this tag, run the following commands in a Linux shell. Set ASSETS to that directory and use an empty output directory.

~~~sh
ASSETS=/path/to/downloads
(cd "$ASSETS" && sha256sum -c SHA256SUMS) || exit 1
python -m zipfile -e "$ASSETS/twinresolve-fleet-weights-v1.zip" weights
(cd weights && sha256sum -c CHECKSUMS.txt) || exit 1
~~~

## Inference and evaluation

Use a clean Linux checkout with Python 3.12 and a C++17 compiler. Preserve LF line endings for the calibration file. Each call compiles the solver, simulates 128 vehicle sessions for the same three controllers and compares the resulting mean unmet energy per session to the stored reference.

~~~sh
python -m pip install -r requirements.txt
python tools/infer_fleet.py 0 --panel 0 --controllers weights
python tools/infer_fleet.py 1 --panel 0 --controllers weights
~~~

Run `python tools/verify_fleet.py 0 --workers 2` and `python tools/verify_fleet.py 1 --workers 2` for all 913,792 sessions. Those commands use the identical files in `evidence/fleet/`. See the [paired controller comparisons](evidence/registered_tables/02_Pointwise_and_simultaneous_comparisons_for_FULL.csv) for the reported contrasts.

## Verification scope

Panel 0 was checked against the stored shortfall for each of the three controllers in each regime with a tolerance of 0.00001 kWh. The full study covers 3,212 confirmation and 3,927 stress panels. The integrated controller left more demand unmet than the six-hour physics controller in both regimes.
