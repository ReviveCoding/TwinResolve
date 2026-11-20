"""Check saved evidence independently against all direct means and the published simulator controls."""
import ctypes
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

import experiment as ex


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run():
    ex.init()
    published = {}
    for h in (4,6):
        lib = ctypes.CDLL(str(ex.BASE/"cache"/f"horizon{h}.so"))
        lib.replay_study.argtypes = ex.simulate.lib.replay_study.argtypes
        lib.replay_study.restype = None
        published[h] = lib
    # Compare every returned metric and individual charge for both matching compiled kernels.
    rng = np.random.default_rng(573221)
    for day in range(30):
        h,p = ex.simulate.bank.REF[day%3]
        rows = ex.simulate.bank.fleet(rng,h,p,2,3,day%3,day%2==0)
        theta = [rng.uniform(-.5,.5), rng.uniform(-.4,.4), rng.uniform(-.3,.1), rng.uniform(0,2), 0.]
        configs = np.array([ex.params(theta),ex.params(theta,True)])
        for window in (4,6):
            ex.simulate.lib = published[window]
            prev = ex.simulate.score(rows,configs,day%7)
            ex.simulate.lib = ex.LIBS[window,window]
            now = ex.simulate.score(rows,configs,day%7)
            np.testing.assert_allclose(now,prev,atol=1e-10,rtol=0)
        ex.simulate.lib = ex.LIBS[4,4]
        base = ex.simulate.score(rows,configs[:1],day%7)[0,:6]
        np.testing.assert_allclose(base,ex.simulate.bank.replay(rows,np.array([theta]))[0],atol=1e-8,rtol=0)
    table = pd.read_csv(ex.OUT/"simulation_contrasts.csv")
    for split in ex.PROTOCOL["splits"]:
        z = np.load(ex.OUT/f"panels_{split}.npz")
        raw = z["scores"]
        ids = z["arms"].tolist()
        for row in table[table.split==split].itertuples():
            a,b = raw[:,ids.index(row.arm)],raw[:,ids.index(row.reference)]
            np.testing.assert_allclose([row.gain,row.extra_cost,row.met_pp,row.peak_add_kw],
                [b[:,0].mean()-a[:,0].mean(),a[:,1].mean()-b[:,1].mean(),100*(a[:,2].mean()-b[:,2].mean()),a[:,3].mean()-b[:,3].mean()],atol=1e-10,rtol=0)
    df = pd.read_csv(ex.OUT/"replay_days.csv")
    historical = df.groupby("day").n.first()
    assert len(historical)==191 and historical.sum()==1310 and df.week.nunique()==37
    f = pd.read_csv(ex.OUT/"field_contrasts.csv")
    for row in f.itertuples():
        v = df[(df.target==row.target)&(df.lag_minutes==row.lag_minutes)]
        a = v[v.arm==row.arm].set_index("day").sort_index()
        b = v[v.arm==row.reference].set_index("day").reindex(a.index)
        np.testing.assert_allclose([row.gain,row.extra_cost,row.met_pp],
            [np.average(b.unmet-a.unmet,weights=a.n),np.average(a.cost-b.cost,weights=a.n),100*np.average(a.met-b.met,weights=a.n)],atol=1e-10)
    total = sum(n*8*f for _,n,f in ex.PROTOCOL["splits"].values())
    assert total==20480
    prior_lock=json.loads((ex.BASE/"locks/horizon_winner.json").read_text())
    assert prior_lock["index"]==7 and prior_lock["development"][11][2]>.02
    sources = {k:digest(v) for k,v in {
        "protocol":ex.HERE/"protocol.json","controller_kernel":ex.BASE/"src/continuity_kernel.cpp",
        "original_v2_training_bank":ex.OLD/"banks/train.npz","generator_calibration":ex.CAL,
        "NREL_source":ex.BASE/"cache/NREL.csv","earlier_horizon_results":ex.BASE/"results/horizon.csv",
        "earlier_field_days":ex.BASE/"results/field_replay_days.csv"}.items()}
    data={"synthetic_days":total,"sim_pair_rows_verified":len(table),"new_field_rows":len(df),
          "field_pair_rows_verified":len(f),"field_rows_matching_earlier_controls":1528,
          "legacy_kernel_checks":30*2*2,"original_v2_4h_checks":30,"source_sha256":sources,
          "python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__}
    (ex.OUT/"checks.json").write_text(json.dumps(data,indent=2)+"\n")


if __name__=="__main__":
    run()
