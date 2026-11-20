"""Extract the frozen controller inputs and panel references from the registered release."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FLEET = ROOT / "evidence/fleet"
REGISTERED = ROOT / "experiments/registered"
POLICIES = ("H0735", "P0M", "FULLintegrated")


def extract(archive_path):
    manifest = json.loads((ROOT / "experiments/releases.json").read_text())
    with archive_path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != manifest["registered"]["sha256"]:
            raise ValueError("Registered archive checksum mismatch")
    FLEET.mkdir(exist_ok=True)
    with ZipFile(archive_path) as archive:
        for name in ("twinresolve_next/input/calibration.csv", "twin_exec487/archive/src/trees.inc"):
            dest = REGISTERED / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(archive.read(name))

        def array(name):
            return np.load(io.BytesIO(archive.read("twin_exec487/" + name)))

        for reg in range(2):
            with array(f"data/pars_3_{reg}.npz") as pars, array(f"data/integrated_par_{reg}.npz") as integrated:
                frozen = {"fixed": pars["fixed"], "mix": pars["mix"], "integrated": integrated["par"]}
            with array(f"data/cohort_0_{reg}.npz") as training:
                days = training["day"].reshape(-1, 8, 11)
                ids = np.random.default_rng([770013, reg]).choice(len(days), 32, replace=False)
                frozen["training_days"] = days[ids]
            with array(f"data/heads_{reg}.npz") as heads:
                frozen.update({k: heads[k] for k in ("weights", "center", "scale")})
            for key, name in (("lut", "current_lookup"), ("margin", "current_margin"),
                              ("network", f"gnn_{reg}"), ("five_min_margin", "five_min_margin")):
                frozen[key] = array("data/" + name + ".npy")
            np.savez_compressed(FLEET / f"controllers_{reg}.npz", **frozen)

            reference = {}
            with array(f"data/cohort_3_{reg}.npz") as cohort:
                days = cohort["day"]
                day_hash = hashlib.sha256(days.tobytes()).hexdigest()
                if reg == 1:
                    # Only the stress demand multiplier uses an exponential.
                    reference["demand_kwh"] = days[..., 3]
                    exact_fields = np.delete(days, 3, axis=-1)
                    reference["other_fields_sha256"] = hashlib.sha256(exact_fields.tobytes()).hexdigest()
            for policy in POLICIES:
                with array(f"results/panel/3_{reg}_legacy_{policy}.npz") as result:
                    reference[policy] = result["panels"][:, 0]
            np.savez_compressed(FLEET / f"reference_{reg}.npz", **reference, day_sha256=day_hash)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registered_archive", type=Path)
    extract(parser.parse_args().registered_archive)
