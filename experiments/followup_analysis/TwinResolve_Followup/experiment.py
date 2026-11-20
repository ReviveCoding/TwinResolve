"""Targeted confirmatory replication and controlled horizon diagnostic for TwinResolve."""
import ctypes
import json
import multiprocessing as mp
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = Path(os.environ.get("TWIN_BASE", HERE.parent / "twin_complete")).resolve()
sys.path.insert(0, str(BASE / "src"))
import simulate
import reserve
import control
from setup_kernel import OLD

PROTOCOL = json.loads((HERE / "protocol.json").read_text())
CAL = Path(os.environ.get("TWIN_CAL", HERE.parent / "twin_experiment/evidence/simulation_calibration.csv")).resolve()
OUT = HERE / "data"
NAMES = ["v2_4", "matched_4", "uniform_4", "tariff_4_4", "tariff_4_6", "tariff_6_4", "tariff_6_6", "neutral_6"]
METRICS = ["unmet", "cost", "met", "peak", "violations", "solves", "recovered", "displaced", "helped", "harmed"]
FLAT = [1., 1., 1.]
TARIFF = PROTOCOL["tariff_duration_multipliers"]
WINDOWS = [(4,4), (4,6), (6,4), (6,6)]


def build():
    (HERE / "build").mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    source = (BASE / "src/continuity_kernel.cpp").read_text()
    assert source.count("H=48,") == source.count("double(H)/left") == 1
    for horizon, quota in WINDOWS:
        code = source.replace("H=48,", f"H={12*horizon},").replace("double(H)/left", f"double({12*quota})/left")
        target = HERE / "build" / f"h{horizon}q{quota}.so"
        subprocess.run(["g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-x", "c++", "-", "-o", str(target)], input=code, text=True, check=True)


def init():
    global LIBS
    simulate.init(str(CAL))
    signature = simulate.lib.replay_study.argtypes
    LIBS = {}
    for horizon, quota in WINDOWS:
        lib = ctypes.CDLL(str(HERE / "build" / f"h{horizon}q{quota}.so"))
        lib.replay_study.argtypes = signature
        lib.replay_study.restype = None
        LIBS[horizon, quota] = lib


def params(theta, tariff=False):
    return [*theta, int(tariff), 0, 0, *theta[:2], 0, *(TARIFF if tariff else FLAT), 0]


def specs(vectors):
    groups = [[], [], [], []]
    for selected, matched, uniform in vectors:
        p = params(selected, True)
        groups[0].extend([params(selected), params(matched), params(uniform), p])
        groups[1].append(p)
        groups[2].append(p)
        groups[3].extend([p, params(selected)])
    return [np.unique(np.round(a, 10), axis=0, return_inverse=True) for a in groups]


def bench(rows, day, matrices):
    parts = []
    for win, (unique, pos), number_arms in zip(WINDOWS, matrices, [4,1,1,2]):
        simulate.lib = LIBS[win]
        scores = simulate.score(rows, unique, day)[pos]
        parts.append(scores.reshape(-1, number_arms, 8+len(rows)))
    out = np.concatenate(parts, axis=1)
    difference = out[:,:,8:] - out[:,0:1,8:]
    outcome = np.concatenate([out[:,:,:6], np.maximum(difference,0).mean(-1,keepdims=True),
                              np.maximum(-difference,0).mean(-1,keepdims=True), (difference>.1).mean(-1,keepdims=True),
                              (difference<-.1).mean(-1,keepdims=True)], axis=-1)
    assert out[:,:,4].max() == 0
    np.testing.assert_allclose(out[:,:,0], (rows[:,3]-out[:,:,8:]).mean(-1), atol=1e-7)
    return outcome.mean(0)


def work(task):
    split, panel, case_vectors, metas = task
    code, _, futures = PROTOCOL["splits"][split]
    count = PROTOCOL["cases_per_panel"]
    total = np.zeros((len(NAMES),len(METRICS)))
    for case in range(count):
        matrices = specs(case_vectors[case])
        for day in range(futures):
            rng = np.random.default_rng([PROTOCOL["rng_namespace"], code, panel, case, 1, day])
            rows = simulate.bank.fleet(rng, *metas[case], split=="stress")
            total += bench(rows, rng.integers(7), matrices)
    return panel, total/(count*futures)


def run():
    build()
    init()
    train = control.read("train", OLD/"banks")
    models = [control.train(train,s) for s in control.SEEDS]
    lam = json.loads((OLD/"outputs/controller_lock.json").read_text())["lam"]
    reserve.NS = PROTOCOL["rng_namespace"]
    reserve.SETS.update(PROTOCOL["splits"])
    for split in PROTOCOL["splits"]:
        p,x,meta = reserve.histories(split)
        ns = len(x)
        ii, jj = np.arange(ns)[:,None], np.arange(8)[None,:]
        all_vectors = []
        for model in models:
            _,v,a = control.view_and_action(model,x,lam)
            m = np.choose(a,[0,4,4,3])
            all_vectors.append(np.stack([p[ii,jj,v,1,a],p[ii,jj,v,1,m],p[:,:,0,1,4]], axis=2))
        vectors = np.stack(all_vectors,axis=2)
        jobs = [(split,i,vectors[i],meta[i]) for i in range(ns)]
        with mp.get_context("fork").Pool(int(os.environ.get("TWIN_WORKERS","4")),initializer=init) as pool:
            finished = sorted(pool.imap_unordered(work,jobs))
        scores = np.stack([t for i,t in finished])
        np.savez_compressed(OUT / f"panels_{split}.npz", scores=scores, arms=NAMES, metrics=METRICS)
        print(split, ns, "panels finished", flush=True)


if __name__ == "__main__":
    run()
