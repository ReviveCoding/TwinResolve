"""Check cluster denominators, original code hashes, matched arms and the locked decision."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import experiment as exp


def run():
    src=Path(__file__).resolve().parent
    res=src.parent/'results'
    lock=json.loads((src.parent/'evidence/analysis_lock.json').read_text())
    protocol=src.parent/'evidence/TwinResolve_Final_Design_KO.md'
    assert hashlib.sha256(protocol.read_bytes()).hexdigest()==lock['design']
    for f,sha in lock['source'].items():
        assert hashlib.sha256((src/f).read_bytes()).hexdigest()==sha,f
    p=pd.read_csv(res/'sim_panels.csv.gz')
    assert not p.duplicated(['seed','split','group','budget','arm']).any()
    assert len(p)==3*(32+64+32)*3*10
    assert (p.blocks<=p.budget*8).all() and (p.queries<=p.budget*4).all()
    assert (p.violations==0).all()
    keys=['seed','split','budget','group']
    A=p[p.arm=='TwinResolve'].set_index(keys).sort_index()
    B=p[p.arm=='same_info_joint'].set_index(keys).sort_index()
    np.testing.assert_array_equal(A[['queries','blocks']],B[['queries','blocks']])
    c=pd.read_csv(res/'sim_cases.csv.gz')
    aa=c[c.arm=='TwinResolve'].set_index(['seed','split','group','case']).sort_index()
    bb=c[c.arm=='same_info_joint'].set_index(aa.index.names).sort_index()
    np.testing.assert_array_equal(aa.probe,bb.probe)
    np.testing.assert_array_equal(np.where(aa.action.isin([1,2]),4,aa.action),bb.action)
    main=json.loads((res/'sim_primary.json').read_text())['ood_1.0']
    days=(B.unmet_kwh-A.unmet_kwh).xs(('ood',1.0),level=('split','budget')).groupby('group').mean().to_numpy()
    assert len(days)==64
    np.testing.assert_allclose(exp.bootstrap(days),main['unmet_delta'],atol=1e-12)
    base=json.loads((res/'acn_official.json').read_text())
    oq=pd.read_csv(res/'acn_official_cases.csv.gz')
    assert len(oq)==3*64*8*2 and oq.violations.sum()==0
    pp=oq.groupby(['group','arm']).unmet.mean().unstack()
    np.testing.assert_allclose(exp.bootstrap((pp.same_info_joint-pp.TwinResolve).to_numpy()),base['delta'],atol=1e-12)
    assert len(pd.read_csv(res/'representation_training.csv'))==12
    assert len(pd.read_csv(res/'representation_patches.csv'))==9
    assert len(pd.read_csv(res/'intervention_controls.csv'))==3*(64+2)
    assert len(pd.read_csv(res/'multistate_probes.csv'))==9
    assert (pd.read_csv(res/'real_behavior.csv').query("cohort=='caltech_all'").sessions==1252).all()
    verdict=bool(main['unmet_delta'][0]>=lock['gates'][0] and main['unmet_delta'][1]>0 and main['cost_increase'][2]<=lock['gates'][1] and main['violation_means']==0)
    result={'source_hashes_checked':len(lock['source']),'paired_arm_panel_rows':len(A),'matched_case_rows':len(aa),
            'official_battery_replayer_rows':len(oq),'unique_ood_query_sessions':64*8*8,
            'equal_case_probe_and_step_count':True,'no_pilot_violations':True,'locked_material_success':verdict}
    (res/'verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))


if __name__=='__main__':run()
