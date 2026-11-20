"""Recompute all published follow-up contrasts from the saved paired panels and replay days."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "data"
P = json.loads((HERE/"protocol.json").read_text())
MAIN = "tariff_6_6"


def draws(n, seed):
    return np.random.default_rng(seed).integers(n,size=(10000,n))


def bounds(values, ix, weights=None):
    x = np.asarray(values)
    w = np.ones_like(x) if weights is None else np.asarray(weights)
    assert x.shape==w.shape and (w>0).all()
    boot = (x*w)[ix].sum(axis=1)/w[ix].sum(axis=1)
    return [np.average(x,weights=w), *np.quantile(boot,[.025,.975])]


def simulation():
    records, mechanisms, audit = [], [], []
    for split,(_,panels,futures) in P["splits"].items():
        z = np.load(OUT/f"panels_{split}.npz")
        arms = list(z["arms"])
        metrics = list(z["metrics"])
        x = z["scores"]
        assert x.shape==(panels,len(arms),len(metrics))
        assert np.isfinite(x).all() and x[:,:,metrics.index("violations")].max()==0
        assert (x[:,:,metrics.index("harmed")]+x[:,:,metrics.index("helped")]<=1+1e-8).all()
        ix = draws(panels,260113)
        by = {a:x[:,i,:] for i,a in enumerate(arms)}
        for name in arms:
            for reference in arms:
                if name==reference:
                    continue
                a,b = by[name],by[reference]
                gain = bounds(b[:,0]-a[:,0],ix)
                cost = bounds(a[:,1]-b[:,1],ix)
                eligible = gain[0]>=.1 and gain[1]>0 and cost[-1]<=.02 and a[:,4].max()==0
                records.append([split,name,reference,panels,a[:,0].mean(),b[:,0].mean(),*gain,
                                100*gain[0]/b[:,0].mean(),*cost,*bounds(100*(a[:,2]-b[:,2]),ix),
                                *bounds(a[:,3]-b[:,3],ix),a[:,4].max(),eligible])
            aa = by[name]
            np.testing.assert_allclose(by["v2_4"][:,0]-aa[:,0],aa[:,6]-aa[:,7],atol=1e-8)
            audit.append([split,name,panels,futures,aa[:,6].mean(),aa[:,7].mean(),
                          *bounds(aa[:,8]*100,ix),*bounds(aa[:,9]*100,ix)])
        # Lower deficit is better. Factor effects are reductions in kWh when changing each factor.
        a,b,c,d = [by["tariff_"+s][:,0] for s in ["4_4","4_6","6_4","6_6"]]
        effects = {"window_4_to_6_at_fixed_quota4":a-c,"window_4_to_6_at_fixed_quota6":b-d,
                   "quota_4_to_6_at_fixed_window4":a-b,"quota_4_to_6_at_fixed_window6":c-d,
                   "interaction":(b-d)-(a-c),"change_both":a-d}
        for name,vec in effects.items():
            mechanisms.append([split,name,*bounds(vec,ix)])
    pd.DataFrame(records,columns="split arm reference panels unmet reference_unmet gain lo hi relative_pct extra_cost cost_lo cost_hi met_pp met_lo met_hi peak_add_kw peak_lo peak_hi violations pass_original_gate".split()).to_csv(OUT/"simulation_contrasts.csv",index=False)
    pd.DataFrame(mechanisms,columns="split contrast gain lo hi".split()).to_csv(OUT/"mechanisms.csv",index=False)
    pd.DataFrame(audit,columns="split arm panels futures_per_case recovered displaced helped_pct helped_lo helped_hi harmed_pct harmed_lo harmed_hi".split()).to_csv(OUT/"vehicles.csv",index=False)


def field():
    df = pd.read_csv(OUT/"replay_days.csv")
    records, interaction = [],[]
    for (target,lag),grp in df.groupby(["target","lag_minutes"]):
        for name in ["tariff_4_4", MAIN, "tariff_4_6","tariff_6_4"]:
            for ref in ["neutral_4","neutral_6","tariff_4_4"]:
                if name==ref:
                    continue
                keys = ["day","week","n"]
                both = grp[grp.arm==name].merge(grp[grp.arm==ref],on=keys,validate="1:1",suffixes=("_a","_b"))
                assert len(both)==191 and both.n.sum()==1310
                for metric, suffix, scale in [("unmet","gain",-1),("cost","extra_cost",1),("met","met_pp",100)]:
                    both[suffix] = (both[metric+"_a"]-both[metric+"_b"])*scale*both.n
                totals = both.groupby("week")[["gain","extra_cost","met_pp","n"]].sum()
                ix = draws(len(totals),260114)
                output = [bounds(totals[m]/totals.n,ix,totals.n) for m in ["gain","extra_cost","met_pp"]]
                records.append([target,lag,name,ref,len(totals),len(both),both.n.sum(),*output[0],*output[1],*output[2],both.violations_a.max()])
    for target,grp in df.groupby("target"):
        u = grp.pivot(index=["week","day","n"],columns=["lag_minutes","arm"],values="unmet")
        n = u.index.get_level_values("n").to_numpy()
        for name,ref in [("tariff_4_4","neutral_4"),(MAIN,"neutral_4"),(MAIN,"neutral_6")]:
            delta = (u[10,ref]-u[10,name])-(u[0,ref]-u[0,name])
            m = pd.DataFrame({"sum":delta*n,"n":n}).groupby("week").sum()
            interaction.append([target,name,ref,len(m),*bounds(m["sum"]/m.n,draws(len(m),260114),m.n)])
    pd.DataFrame(records,columns="target lag_minutes arm reference weeks days sessions gain lo hi extra_cost cost_lo cost_hi met_pp met_lo met_hi violations".split()).to_csv(OUT/"field_contrasts.csv",index=False)
    pd.DataFrame(interaction,columns="target arm reference weeks diff_10minus0 lo hi".split()).to_csv(OUT/"field_lag_sensitivity.csv",index=False)


if __name__=="__main__":
    simulation()
    field()
