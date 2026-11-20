"""Retrain both registered loss variants on simulated battery pairs and verify their effects."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "evidence/interventions/reference.csv"


def check_results(result_file):
    # "null" is the intervention name for the zero-effect control.
    actual = pd.read_csv(result_file, keep_default_na=False)
    actual = actual.loc[actual.subset.eq("all")]
    expected = pd.read_csv(REFERENCE, keep_default_na=False)
    keys = ["seed", "effect_loss", "intervention"]
    actual, expected = (frame.set_index(keys, verify_integrity=True).sort_index() for frame in (actual, expected))
    pd.testing.assert_index_equal(actual.index, expected.index)
    np.testing.assert_array_equal(actual.n, np.full(len(expected), 1536))
    if not np.isfinite(actual[["effect_MAE_A", "forecast_MAE_A", "gt2A"]]).all().all():
        raise ValueError("Non-finite intervention metric")
    # Fixed controls do not depend on Torch. Learned subspaces can vary across CPU math libraries.
    for name in ("null", "observable_ridge", "sham"):
        np.testing.assert_allclose(actual.xs(name, level="intervention").effect_MAE_A,
                                   expected.xs(name, level="intervention").effect_MAE_A, rtol=0, atol=1e-7)
    rank4 = actual.xs("rank4", level="intervention").effect_MAE_A.unstack()
    reference = expected.xs("rank4", level="intervention").effect_MAE_A.unstack()
    np.testing.assert_allclose(rank4, reference, rtol=0, atol=0.02)
    if not (rank4[True] < rank4[False]).all():
        raise ValueError("Matched-donor loss did not improve rank-4 effect MAE for every registered seed")
    return rank4


def verify():
    sys.path.insert(0, str(ROOT / "experiments/transfer/TwinResolve_Research_Transfer/src"))
    sys.path.insert(0, str(ROOT / "experiments/interventions/TwinResolve/src"))
    import physical

    with TemporaryDirectory() as tmp:
        output = Path(tmp)
        physical.run(output)
        rank4 = check_results(output / "latent_physics.csv")
    print(rank4.rename(columns={False: "no_effect_loss_A", True: "effect_loss_A"}).to_string())
    print(f"Three-seed mean effect MAE: {rank4[False].mean():.6f} -> {rank4[True].mean():.6f} A")


if __name__ == "__main__":
    verify()
