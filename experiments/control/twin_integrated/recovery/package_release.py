"""Collect the validated experiment, fixed public inputs, code and archived measurements."""
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
TOP = ROOT.parent


def paths():
    fixed = [ROOT / "RESULTS_KO.md", ROOT / "protocol.json", ROOT / "results/acceptance.csv",
             ROOT / "results/telemetry_models.csv", ROOT / "results/telemetry_coverage.csv",
             ROOT / "results/candidate_selection.csv", ROOT / "results/lock.json",
             ROOT / "data/boulder.csv.gz"]
    patterns = ["recovery/*.py", "earlier_15min/*", "src/*.py", "src/*.cpp", "src/*.hpp",
                "results/verified_*", "data/*_tree.npz", "data/*_worlds.npz", "data/*_keys.csv",
                "weights/main_1111_*.head", "weights/filter_1_1_*.pt", "build/*.cpp", "build/*.so",
                "build/verified*.log"]
    selected = set(fixed)
    for pattern in patterns:
        selected.update(ROOT.glob(pattern))
    imported = [
        "twin_solutions/kernel.py", "twin_solutions/site_replay.py", "twin_solutions/field_dynamics.py",
        "twin_solutions/data/pilot_events.csv", "twin_solutions/build/window4.so", "twin_solutions/build/window6.so",
        "twin_experiment/evidence/simulation_calibration.csv", "twin_complete/src/people_data.py",
        "twin_complete/src/setup_kernel.py", "twin_complete/src/simulate.py",
        "twin_complete/src/continuity_kernel.cpp", "twin_complete/src/dispatch_study.cpp",
        "twin_complete/cache/study.so", "twin_complete/cache/TwinResolve_Research_Transfer/inputs/cross_models.npz",
    ]
    selected.update(TOP / name for name in imported)
    original = TOP / "twin_complete/cache/TwinResolve_Research_Transfer/src"
    selected.update(original / name for name in ("bank.py", "common.py", "build_dispatch.py",
                    "original_experiment.py", "dispatch.so", "dispatch_cross.cpp", "original_dispatch.cpp"))
    return sorted(selected)


if __name__ == "__main__":
    target = TOP / "outputs/TwinResolve_Cloud_Results_20261120.zip"
    target.parent.mkdir(exist_ok=True)
    required = ["verified_boulder_clean_paired.csv", "verified_boulder_clean_holm.csv",
                "verified_confirmation_paired.csv", "verified_stress_paired.csv"]
    assert all((ROOT / "results" / name).is_file() for name in required)
    hashes = []
    with ZipFile(target, "w", compression=ZIP_DEFLATED, compresslevel=5) as archive:
        for path in paths():
            name = path.relative_to(TOP).as_posix()
            hashes.append(hashlib.sha256(path.read_bytes()).hexdigest() + "  " + name)
            archive.write(path, name)
        archive.writestr("SHA256SUMS.txt", "\n".join(hashes) + "\n")
    with ZipFile(target) as archive:
        assert archive.testzip() is None
    print(len(hashes), "files;", target.stat().st_size, "bytes;", target)
