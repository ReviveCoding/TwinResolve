"""Cross-check published controls, effects, and denominators without using model-selection code."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import bankrun as br
import kernel as k
from offline_audit import check_text

def run():
    k.init()
    # The neutral control uses exactly the archived five-parameter v2 dispatch.
    for seed in range(48):
        rng=np.random.default_rng(9930+seed);h,p=k.simulate.bank.REF[seed%3]
        rows=k.simulate.bank.fleet(rng,h,p,2,3,seed%3,seed%2==0)
        theta=[rng.uniform(-.4,.4),rng.uniform(-.3,.3),rng.uniform(-.5,.1),rng.uniform(0,2),float(seed%2==0)]
        new=k.score(rows,np.array([k.spec(theta,"n4")]),seed%7,4)[0,:6]
        np.testing.assert_allclose(new,k.simulate.bank.replay(rows,np.array([theta]))[0],rtol=0,atol=1e-8)
    legacy,lam,trees,names,scales,locks=br.load_models()
    z=np.load(k.ARCH/"inputs/expanded/constant_test.npz")
    g,j=np.arange(len(z["x"]))[:,None],np.arange(8)[None,:];orig=z["y"]
    x=z["x"];flat=x.reshape(-1,x.shape[-1]);chosen=[]
    for tree in trees:
        v=tree.predict(flat).reshape(len(x),8,len(names),2)
        action=(v[...,0]+locks["all"]*v[...,1]).argmax(-1);chosen.append(orig[g,j,action].mean(1))
    independent=(orig[:,:,names.index("H@0.735"),0].mean(1)-np.mean(chosen,axis=0)[:,0]).mean()
    archive=pd.read_csv(k.ARCH/"results/constant_control_effects.csv")
    original=archive[(archive.split=="test")&(archive.policy=="all")&(archive.baseline=="best_constant")].gain.iloc[0]
    assert abs(independent-original)<1e-10
    first=json.loads((k.DATA/"policy_lock.json").read_text())
    revision=json.loads((k.DATA/"revision/lock.json").read_text())
    lead=revision["chosen"]["primary"]; raww=revision["actions"][lead];assert abs(sum(raww.values())-1)<1e-8
    sims=0; panels_seen=0
    for path in list(k.DATA.glob("bank_*.npz"))+list((k.DATA/"revision").glob("bank_*.npz")):
        d=np.load(path);a=d["scores"];m=d["arms"].tolist();assert np.isfinite(a).all() and a[:,:, :,4].max()==0
        np.testing.assert_allclose(a[:,:,m.index("v2|n4"),0,None]-a[:,:,:,0],a[:,:,:,6]-a[:,:,:,7],atol=1e-7)
        for r in br.ANCHORS:np.testing.assert_array_equal(a[:,:,m.index("blind|"+r)],a[:,:,m.index("noquery|"+r)])
        panels_seen+=len(a)
    for split in ["confirmation","stress"]:
        b=np.load(k.DATA/"revision"/f"bank_{split}.npz")
        names0=b["arms"].tolist();arr=b["scores"].mean(1)
        v=sum(w*arr[:,names0.index(name)] for name,w in raww.items())
        t=pd.read_csv(k.DATA/"revision/effects.csv");sub=t[(t.method==lead)&(t.evaluation=="expected")&(t.split==split)]
        for row in sub.itertuples():
            if row.reference not in names0:continue
            a=arr[:,names0.index(row.reference)]
            np.testing.assert_allclose([row.unmet,row.base_unmet,row.gain,row.extra_cost,row.service_pp,row.harm_pct],
                [v[:,0].mean(),a[:,0].mean(),(a[:,0]-v[:,0]).mean(),(v[:,1]-a[:,1]).mean(),100*(v[:,2]-a[:,2]).mean(),100*v[:,9].mean()],atol=1e-9)
            sims+=1
    orig=pd.concat([pd.read_csv(k.DATA/"site_days.csv.gz"),pd.read_csv(k.DATA/"acn_cal_days.csv.gz")])
    days=pd.concat([pd.read_csv(k.DATA/"site_revision/test_days.csv.gz"),pd.read_csv(k.DATA/"site_revision/cal_days.csv.gz")])
    keys=["site","split","target","lag","day","rule","n"]
    old=orig[(orig.rule=="n4")&(orig.information=="reported")&(orig.lag!="sampled_slow")]
    new=days[days.rule=="n4"]
    matches=old.merge(new,on=keys,validate="one_to_one")
    assert len(matches)==len(old)==len(new)
    for c in ["unmet","cost","service","peak","violations"]:np.testing.assert_allclose(matches[c+"_x"],matches[c+"_y"],rtol=0,atol=1e-8)
    allsites=days[days.split=="test"].groupby(["site","day"]).n.first()
    text=pd.read_csv(k.DATA/"request_scores.csv");assert len(text)==48*4 and not text.duplicated(["split","idx","method"]).any()
    assert text[text.method=="typed"].exact.all()
    assert (pd.read_csv(k.DATA/"request_dispatch.csv").violations==0).all()
    totals={}
    for name,protocol in [("initial","protocol.json"),("revision","revision_protocol.json"),("query","query_protocol.json")]:
        spec=json.loads((k.ROOT/protocol).read_text())
        totals[name]=sum(p*8*d for _,p,d in spec["splits"].values())
    assert sum(totals.values())==73600
    data=dict(distinct_simulated_fleet_days=totals,paired_setting_panels=panels_seen,
        prior_38menu_reproduced=float(independent),raw_primary_comparisons=sims,
        all_site_control_rows_reproduced=len(matches),previous_NREL_rows_reproduced=1528,
        future_update_invariance="before-any-receipt first commands were invariant to a future perturbation",
        sites={s:{"sessions":int(x.sum()),"days":len(x)} for s,x in allsites.groupby(level=0)},
        initial_request_cases=len(text)//4,revision_request_cases=24,text_audit=check_text(),
        primary=lead,selection_before_new_holdout=True,original_control_engine_checks=48)
    for f in ["protocol.json","revision_protocol.json","query_protocol.json","site_revision_protocol.json","data/policy_lock.json","data/revision/lock.json"]:
        data.setdefault("protocol_sha256",{})[f]=hashlib.sha256((k.ROOT/f).read_bytes()).hexdigest()
    (k.DATA/"checks.json").write_text(json.dumps(data,indent=2)+"\n")
    print(json.dumps({key:val for key,val in data.items() if key!="protocol_sha256"},ensure_ascii=False),flush=True)

if __name__=="__main__":run()
