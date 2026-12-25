# TwinResolve

TwinResolve studies whether better predictions of EV charging current lead to better decisions when several vehicles share a feeder. The project connects measured command-response forecasting, simulation of constrained charging policies, and interventions on learned battery representations.

## Results

| Question | Result | Evidence |
| --- | --- | --- |
| Does residual learning improve actual current predictions? | Office 1 MAE fell from 3.706 to 1.607 A across 698 sessions. JPL MAE fell from 1.968 to 1.626 A across 310 sessions. Both comparisons use directional physics as the baseline. | [Field results](evidence/registered_tables/09_Metered_current_and_five_minute_charge_forecasting.csv) |
| Can metered redispatch improve service and cost? | Against the earlier cost-oriented mixture, the five-minute controller reduced unmet demand by 0.2072/0.2438 kWh and cost by 3.17/2.84 cents per session under normal/stress conditions in 22,528 simulated sessions. | [Paired comparisons](experiments/metered/twin_dispatch_revision/pairwise.csv) |
| Do the improvements persist with stronger control baselines? | Across 913,792 paired simulated sessions, the integrated controller left 0.0241/0.0240 kWh more unmet per session than six-hour planning with directional physics. Its corrected driver harm rates versus the prior four-hour controller exceeded the 18% limit. | [Controller comparisons](evidence/registered_tables/02_Pointwise_and_simultaneous_comparisons_for_FULL.csv) · [Driver outcomes](evidence/registered_tables/11_Vehicle_harm_corrections.csv) |
| Can a restricted representation preserve a simulated physical intervention? | Intervention supervision reduced current-change MAE from 0.558 to 0.445 A for the same four-dimensional Transformer subspace on 1,536 held-out ACN-Sim intervention pairs. | [Intervention study](evidence/study_tables/32_Battery_interventions.csv) |

The [technical report](technical-report.pdf) covers baseline definitions, uncertainty intervals, failed acceptance criteria, and experimental scope.

## Reproduce from a clean checkout

The following CPU checks run offline after dependency installation. The reference environment used Python 3.12 on Linux.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

For a quick ledger audit, run `python -m twinresolve registry`. It checks the registered conditions and contrasts without refitting field models or solving the dispatch problems. Two contrasts have no full-fleet estimate and must stay in the registry.

For all five checks and the regression suite, run the following in the same environment.

```sh
python -m twinresolve verify
python -m unittest discover -s tests -v
```

Run a single check with `python -m twinresolve TASK`.

| Task | Work performed |
| --- | --- |
| `field` | Refit the directional physical model, direct gradient boosting and physics-residual gradient boosting. Compare nine MAEs across three sites to the published precision. |
| `dispatch` | Recompute policy scores, worst-decile loss and paired bootstrap intervals for 24 comparisons on 1,536 normal and 1,280 stress charging days. |
| `geometry` | Re-enumerate 5,832 small networks and compare directional marginal values on 17,496 vehicle cases with the frozen results. |
| `oracles` | Solve finite-scenario linear and integer programs and compare 600 objective rows across 120 instances with the release table. |
| `registry` | Reconcile 487 condition identifiers and 46 prespecified contrasts with the ledger, including the two contrasts without a full-fleet estimate. |

GitHub Actions runs the five checks and the regression tests on pushes and pull requests to `main`. The fleet and transformer checks run in three additional jobs. They have separate entry points and dependencies.

| Job | Inputs, computation and acceptance criteria |
| --- | --- |
| Fleet replay, confirmation and stress | Regenerates the held-out fleets from Caltech calibration records and the registered seeds. Checks the generated inputs against the archive and replays three frozen controllers (fixed H0735, six-hour physical P0M, and FULLintegrated) through the C++ solver. Checks feasibility and mean unmet energy for each controller and panel against the registered release (absolute tolerance 0.00001 kWh). Confirmation inputs and ten of the eleven stress fields must match their archived SHA-256 digests exactly. The stress simulator applies an exponential to energy demand. This field is checked for every vehicle within four double-precision steps (ULPs) to allow for differences between CPU math implementations. The 3,212 confirmation and 3,927 stress panels contain 913,792 vehicle sessions across both regimes, shared by all three controllers. |
| Transformer retraining | Generates 3,072 training and 1,536 test pairs from the archived ACN-Sim battery implementation. Trains with and without matched-donor loss at seeds 17, 43 and 97. Checks the null, sham and observable ridge controls, the rank-4 effect MAE for each fit (absolute tolerance 0.02 A across CPU implementations), and the direction of all three paired differences. |

Run the extended jobs on Linux with Python 3.12 and a C++17 compiler. The fleet checks use the frozen model weights and panel-specific coefficients. Other historical studies are available through the restore command below.

```sh
python -m pip install -r requirements.txt
python tools/verify_fleet.py 0 --workers 2
python tools/verify_fleet.py 1 --workers 2
python -m pip install -r requirements-transformer.txt
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.10.0+cpu'
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python tools/verify_transformer.py
```

[tools/export_extended.py](tools/export_extended.py) rebuilds the compact fleet fixtures from the hash-verified registered release. The held-out inputs are regenerated independently of the stored reference outcomes.

## Code and data

- [twinresolve/](twinresolve/) contains the entry point and CPU-only field refit. The refit shares the original train and test roles and weights sessions equally.
- [experiments/](experiments/) contains source from 16 historical releases. The stage directories retain their archived module names and relative paths. [releases.json](experiments/releases.json) associates every stage with its original ZIP and SHA-256.
- [evidence/](evidence/) contains the registered comparisons, historical and subgroup tables, and compact numerical inputs needed by the five checks. The field fixture retains command histories, numeric features, current targets and integer session groups. Original session identifiers and raw meter files are omitted.
- The field features come from workplace command traces in [ACN-Data-Static, pinned revision](https://github.com/tongxin-li/ACN-Data-Static/tree/abb7cf15cc7108913e965d4375cc7270d532b65f). The synthetic policy fleets draw from Caltech ACN-Data calibration records and perturb arrival, dwell, requested energy, acceptance, taper and response delay. Battery-intervention pairs vary the simulated taper onset under shared commands and noise in [ACN-Sim](https://ev.caltech.edu/simulator.html).
- [tools/export_field.py](tools/export_field.py) rebuilds the compact field fixture from the registered release’s `twin_exec487/data/field_fresh.npz`. No model prediction is stored in this fixture.

### Restore a historical study

With the original evidence archives in a local directory, restore a study into a new workspace. The restorer checks each archive’s SHA-256, restores the original inputs and applies the repository’s source changes. For metered dispatch it also restores the upstream control release, which provides the sibling simulation engine.

```sh
python tools/restore_study.py metered --archives /path/to/evidence-zips --output restored/metered
python restored/metered/twin_dispatch_revision/verify.py
```

Original release scripts can depend on their archived environment, external public datasets, vendor solvers, or model weights. See each restored release’s documentation and environment records. Full source archives and large external inputs are retained outside Git.

## Implementation changes in this release

The field refit trains six boosted regressors without initializing the neural training stack. The redispatch verifier reuses baseline scores and bootstrap draws across policies, and selects the worst decile by partition. The exact solver constructs a sparse constraint matrix directly. The directional-value enumeration computes the maximum cut score once per network.

On the release machine, seven timed runs of the redispatch verifier after warm-up gave median times of 0.264 s for the archived verifier and 0.135 s for the repository version. Runs alternated order, used the same stored actions, and limited BLAS to one thread. These timings describe the verification script.

## Pretrained weights and inference

Run the fixed, six-hour physics and integrated controllers on one held-out panel using the frozen confirmation and stress parameters.

[Download the weights](https://github.com/ReviveCoding/TwinResolve/releases/tag/fleet-weights-v1) · [Run inference and reproduce the checks](WEIGHTS.md) · [Inference code](tools/infer_fleet.py)
