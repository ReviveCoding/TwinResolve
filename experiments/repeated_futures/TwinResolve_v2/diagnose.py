"""Recalculate paired decisions and the contribution of each hindsight relaxation."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


STATIC = {"no_change":0,"all_H":1,"all_P":2,"all_joint16":4}
IDS = np.arange(8)


def paired_ci(values):
    a=np.asarray(values,dtype=float)
    assert a.shape==(64,)
    rng=np.random.default_rng(263)
    sample=rng.integers(0,len(a),(2000,len(a)))
    low,high=np.quantile(a[sample].mean(axis=1),[.025,.975])
    return [float(a.mean()),float(low),float(high)]


def read_plans(v1):
    cases=pd.read_csv(v1/"results/sim_cases.csv.gz")
    subset=cases[(cases.split=="ood")&(cases.arm=="TwinResolve")]
    assert len(subset)==3*64*8
    return {(s,g):(p.sort_values("case").probe.to_numpy(dtype=int),
                   p.sort_values("case").action.to_numpy(dtype=int))
            for (s,g),p in subset.groupby(["seed","group"])}


def nested(exp,lattice,views,actions):
    """Three nested action sets; the full reference may also spend up to four probes."""
    loss=lattice[:,:,:,0]
    single=(actions==1)|(actions==2)
    fixed=actions.copy()
    fixed[single]=1+np.argmin(loss[IDS[single],views[single],1:3],axis=1)
    admissible=loss[IDS,views,:4]
    free_counts=exp.allocate(admissible[:,[0]]-admissible,8)
    free_view,free_action=exp.oracle(loss[:,:,:4],8,4)
    fallback=actions.copy()
    candidates=np.array([1,2,4])
    fallback[single]=candidates[np.argmin(loss[IDS[single],views[single]][:,candidates],axis=1)]
    return {"modules":(views,fixed),"allocation":(views,free_counts),
            "global":(free_view,free_action),"modules_plus_joint16":(views,fallback)}


def pair_effect(panels,scoring,baseline,method,column="unmet"):
    stage=panels.loc[scoring]
    return paired_ci((stage.xs(baseline,level="policy")[column]-stage.xs(method,level="policy")[column]).sort_index())


def effects_table(panels,dev_simple):
    rows=[]
    for scoring in ("original","B"):
        comparisons=[("joint_v1","v1"),("no_change","v1"),(dev_simple,"v1"),
                     ("fixed_H","v1"),("fixed_P","v1"),
                     ("v1","original_global"),("v1","A_global"),
                     ("v1","original_modules"),("original_modules","original_allocation"),
                     ("original_allocation","original_global"),("v1","A_modules"),
                     ("A_modules","A_allocation"),("A_allocation","A_global"),
                     ("A_modules","A_modules_plus_joint16")]
        for baseline,method in comparisons:
            rows.append([scoring,baseline,method,*pair_effect(panels,scoring,baseline,method),
                         *pair_effect(panels,scoring,method,baseline,"cost")])
    return pd.DataFrame(rows,columns=["score_fleets","baseline","method","unmet_gain",
            "gain_ci_low","gain_ci_high","method_cost_increase","cost_ci_low","cost_ci_high"])


def audit_numeric_heads(exp,bank):
    """The logged head-adaptation quadratic has an exact finite-step solution."""
    targets=bank["ood_x"][:,:,:, [12,14,16]].reshape(-1,3)
    max_error=0.
    for h,p in exp.ACTIONS:
        target_gain=(1-(1-.047*1.12)**np.array([h,h,p]))/1.12
        exact=np.clip(targets*target_gain,[-.7,-.6,-1.0],[.6,.6,.11])
        actual=np.stack([exp.offsets(row,h,p) for row in targets])
        max_error=max(max_error,float(np.abs(exact-actual).max()))
    return {"pairs_of_steps":len(exp.ACTIONS),"tested_target_vectors":len(targets),
            "largest_abs_difference":max_error,
            "unclipped_fraction_of_target_16":(1-(1-.047*1.12)**16)/1.12,
            "unclipped_fraction_of_target_32":(1-(1-.047*1.12)**32)/1.12}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1",type=Path,required=True)
    parser.add_argument("--futures",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    v1=args.v1.resolve();sys.path.insert(0,str(v1/"src"))
    import experiment as exp
    bank=np.load(v1/"cache/paired_bank.npz")
    future=np.load(args.futures)
    assert future["n_per_set"].item()==32 and future["original_max_error"].max()<=1e-10
    arrays={"original":bank["ood_y"],"A":future["A"],"B":future["B"]}
    plans=read_plans(v1)
    dev={k:float(bank["dev_y"][:,:,0,a,0].mean()) for k,a in STATIC.items()}
    dev_simple=min(dev,key=dev.get)
    zero=np.zeros(8,dtype=int); rows=[]; splitrows=[];action_rows=[]
    for (seed,g),(views,actions) in plans.items():
        single=np.isin(actions,[1,2])
        options={"v1":(views,actions),"joint_v1":(views,np.where(single,4,actions)),
                 "fixed_H":(views,np.where(single,1,actions)),"fixed_P":(views,np.where(single,2,actions))}
        for k,a in STATIC.items():options[k]=(zero,np.full(8,a))
        options["all_both32_outside_v1_budget"]=(zero,np.full(8,3))
        for source in ("original","A"):
            for k,item in nested(exp,arrays[source][g],views,actions).items():options[source+"_"+k]=item
        for i in IDS:
            action_rows.append([seed,g,i,int(views[i]),int(actions[i]),int(bank["ood_meta"][g,i,0]),int(bank["ood_meta"][g,i,1])])
        for score_set,arr in arrays.items():
            if score_set=="A":continue
            for name,(q,a) in options.items():
                m=arr[g,IDS,q,a].mean(axis=0)
                rows.append([seed,g,score_set,name,*m])
            sv=arr[g,IDS,views,actions]
            jv=arr[g,IDS,views,options["joint_v1"][1]]
            for k in IDS:
                h,p=bank["ood_meta"][g,k,:2]
                splitrows.append([seed,g,k,score_set,int(h),int(p),int(actions[k]),jv[k,0]-sv[k,0]])
    metrics=["unmet","cost","fulfilled","peak","violations","solves"]
    frame=pd.DataFrame(rows,columns=["seed","panel","score_fleets","policy",*metrics])
    frame.to_csv(args.out/"diagnostic_panels.csv.gz",index=False)
    groups=frame.groupby(["score_fleets","panel","policy"])[metrics].mean()
    groups.groupby(["score_fleets","policy"])[metrics].mean().to_csv(args.out/"policy_means.csv")
    effects=effects_table(groups,dev_simple)
    effects.to_csv(args.out/"paired_effects.csv",index=False)
    meta=pd.DataFrame(action_rows,columns=["seed","panel","case","view","action","h","p"])
    cells=meta.groupby(["view","action"]).size().rename("seed_case_decisions").reset_index()
    cells.to_csv(args.out/"decisions.csv",index=False)
    slices=pd.DataFrame(splitrows,columns=["seed","panel","case","score_fleets","h","p","action","benefit"])
    strata=[]
    for (f,h,p),gr in slices.groupby(["score_fleets","h","p"]):
        a=gr.groupby("panel").benefit.mean()
        strata.append([f,h,p,len(gr)//3,*paired_ci(a),gr.benefit.sum()/slices[slices.score_fleets==f].benefit.sum()])
    pd.DataFrame(strata,columns=["scoring","h","p","distinct_cases","mean","low","high","share_of_signed_total"]).to_csv(args.out/"regimes.csv",index=False)
    inputs={k:arrays[k][...,4].max().item() for k in arrays}
    summary={"old_unseen_panels_reused_for_diagnosis":64,"unique_support_cases":512,
             "new_fleets":512*64,"vehicles_in_new_fleets":512*64*8,
             "persistent_fleets_per_side":32,"all_reconstructed_original_cells_max_difference":float(future["original_max_error"].max()),
             "max_violations_over_lattice":inputs,"simple_dev_scores":dev,"dev_winner":dev_simple,
             "head_solver":audit_numeric_heads(exp,bank),
             "choice_counts_by_action":{int(k):int(v) for k,v in meta.action.value_counts().items()},
             "choice_counts_by_view":{int(k):int(v) for k,v in meta.view.value_counts().items()}}
    original=effects[(effects.score_fleets=="original")&(effects.baseline=="joint_v1")&(effects.method=="v1")].iloc[0]
    primary=json.loads((v1/"results/sim_primary.json").read_text())["ood_1.0"]["unmet_delta"]
    np.testing.assert_allclose(original[["unmet_gain","gain_ci_low","gain_ci_high"]].to_numpy(float),primary,atol=1e-12)
    oracle=effects[(effects.score_fleets=="original")&(effects.baseline=="v1")&(effects.method=="original_global")].iloc[0]
    assert abs(oracle.unmet_gain-.38398683879149514)<1e-9
    for first,later in (("v1","original_modules"),("original_modules","original_allocation"),("original_allocation","original_global")):
        x=groups.loc["original"].xs(first,level="policy").unmet-groups.loc["original"].xs(later,level="policy").unmet
        assert x.min()>=-1e-8
    (args.out/"diagnostic_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(json.dumps(summary,indent=2))


if __name__=="__main__":main()
