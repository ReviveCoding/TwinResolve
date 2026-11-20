"""Rescore fixed v1 support episodes on two independent sets of future fleets."""
import argparse
import hashlib
import multiprocessing as mp
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np

FLEETS_PER_SET = 32
SEED_NAMESPACE = 20261120
CALIBRATION_SHA = "9e2bf20576e4bf520a5a66173349b9b7ad2f713426394682c6c94efac64ed7f6"


def init_worker(run_dir, archive):
    global exp, bank
    import experiment as exp
    exp.ROOT = Path(run_dir)
    exp.SIMLIB = exp.ROOT / "cache" / "dispatch.so"
    exp.init_worker()
    with np.load(archive) as z:
        bank = {k:z[k] for k in ("ood_x","ood_y","ood_meta")}


def score_panel(panel):
    split_index = list(exp.SPLITS).index("ood")
    old_rng = np.random.default_rng(np.random.SeedSequence([20261119, split_index, panel]))
    cases = []
    for initial_case in range(8):
        h, p = exp.REF[(panel*8 + initial_case) % len(exp.REF)]
        sh, sp = old_rng.integers(1, 4, 2)
        support = [exp.day(old_rng, h, p, sh, sp) for _ in range(7)]
        original_fleet = exp.day(old_rng, h, p, sh, sp)
        observations = exp.support_signals(old_rng, support)
        cases.append((h,p,sh,sp,original_fleet,observations))
    old_order = old_rng.permutation(8)
    scores = np.zeros((2, 8, 3, len(exp.ACTIONS), 6))
    largest_error = 0.
    for case, orig_idx in enumerate(old_order):
        h,p,sh,sp,original,observations = cases[orig_idx]
        np.testing.assert_array_equal([h,p,sh,sp],bank["ood_meta"][panel,case])
        np.testing.assert_allclose([f for f,_ in observations],bank["ood_x"][panel,case],rtol=0,atol=1e-12)
        parameters=[exp.offsets(target,*steps) for _,target in observations for steps in exp.ACTIONS]
        unique,inverse=np.unique(np.round(parameters,11),axis=0,return_inverse=True)
        def score(fleet):
            return exp.simulate(fleet,unique)[inverse].reshape(3,len(exp.ACTIONS),6)
        reference=score(original)
        error=np.abs(reference-bank["ood_y"][panel,case]).max()
        largest_error=max(largest_error,float(error))
        if error>1e-10:
            raise ValueError(f"reference mismatch in panel {panel}, case {case}: {error}")
        for group in range(2):
            for draw in range(FLEETS_PER_SET):
                seed=np.random.SeedSequence([SEED_NAMESPACE,split_index,panel,case,group,draw])
                rng=np.random.default_rng(seed)
                fleet=exp.day(rng,h,p,sh,sp)
                scores[group,case]+=score(fleet)/FLEETS_PER_SET
    return panel,scores,largest_error


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1",type=Path,required=True)
    parser.add_argument("--calibration",type=Path,required=True)
    parser.add_argument("--dest",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=6)
    args=parser.parse_args()
    v1=args.v1.resolve()
    if hashlib.sha256(args.calibration.read_bytes()).hexdigest()!=CALIBRATION_SHA:
        raise ValueError("Training calibration digest differs from the v1 release.")
    sys.path.insert(0,str(v1/"src"))
    import experiment as exp
    start=time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="twin_counterfactuals_") as working:
        w=Path(working)
        for d in ("src","cache","evidence"):(w/d).mkdir()
        shutil.copy2(v1/"src/dispatch.cpp",w/"src")
        shutil.copy2(args.calibration,w/"evidence/simulation_calibration.csv")
        exp.ROOT=w;exp.SIMLIB=w/"cache/dispatch.so"
        exp.compile_native()
        shape=(64,8,3,len(exp.ACTIONS),6)
        first=np.empty(shape);second=np.empty(shape);errors=np.empty(64)
        with mp.get_context("fork").Pool(args.workers,initializer=init_worker,initargs=(w,v1/"cache/paired_bank.npz")) as pool:
            for n,(panel,data,err) in enumerate(pool.imap_unordered(score_panel,range(64),chunksize=1),1):
                first[panel],second[panel]=data
                errors[panel]=err
                if n%16==0:print(f"{n}/64 panels, {time.perf_counter()-start:.1f}s",flush=True)
    assert np.all(first[...,4]==0) and np.all(second[...,4]==0)
    args.dest.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.dest,A=first,B=second,original_max_error=errors,
                        n_per_set=FLEETS_PER_SET,namespace=SEED_NAMESPACE)
    print(f"Original reconstruction max error {errors.max():g}",flush=True)

if __name__=="__main__":main()
