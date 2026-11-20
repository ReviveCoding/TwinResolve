"""Numerical consistency, historical reproduction, deployment eligibility and reconstruction of the follow-up."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from banks4 import ROOT,WORK,IN,COUNTS,STAGES,NS,NAMES,FIX,MENU26
from policies import SEEDS,old_query
from evaluate4 import ci
OUT=ROOT/'results'
def rule():
    d=pd.read_csv(OUT/'record_replay.csv');dv=d[d.stage.eq('dev')];cal=d[d.stage.eq('cal')]
    accept=cal.loc[(cal.lo>0)&(cal.cost_hi<=.02)&(cal.violations==0),'arm']
    good=dv[dv.arm.isin(accept)&(dv.lo>0)]
    arm=int(good.sort_values('unmet').iloc[0].arm) if len(good) else 0
    main=json.loads((ROOT/'locks'/'record_replay_choice.json').read_text())['arm']
    tab=d[d.stage.eq('test')&d.arm.isin([arm,main])].copy();tab['selection']=np.where(tab.arm.eq(arm),'require_positive_gain_on_both_previous_periods','original_development_gain_and_calibration_cost')
    tab.to_csv(OUT/'record_replay_gate_sensitivity.csv',index=False)
def audit():
    locks=json.loads((ROOT/'locks'/'policies.json').read_text())
    assert (len(NAMES),len(MENU26),FIX)==(38,26,7)
    model=joblib.load(WORK/'models.joblib')
    z=np.load(IN/'original_constant_test.npz');x=z['x'];y=z['y'];row=np.arange(len(x))[:,None];c=np.arange(8)
    old=[m.predict(x.reshape(-1,x.shape[-1])).reshape(len(x),8,38,2)[...,0].argmax(-1) for m in model['old']]
    gain=(y[:,:,FIX,0].mean(1)-np.mean([y[row,c,a,0].mean(1) for a in old],axis=0)).mean()
    assert abs(gain-.05894062)<5e-8,gain
    auditlog={'archived_replication_kwh':gain,'actions':len(NAMES),'menu26':len(MENU26),'folds':4,'wave1':{},'wave2':{}}
    for s in STAGES:
        p=pd.read_csv(OUT/(s+'_policies.csv')) if s!='train' else None
        if p is None:continue
        assert p.shape[0]==183 and p.policy.nunique()==183 and p.violations.max()==0
        dec=np.load(WORK/(s+'_decisions.npz'))
        for k in dec.files:
            v=dec[k];assert ((v[:,0]>0).sum(-1)==4).all() and (v[:,1]>=0).all() and (v[:,1]<38).all()
            if k.startswith('26|') or k=='old26':assert np.isin(v[:,1],MENU26).all()
        if s in ('test','stress'):
            f=np.load(OUT/(s+'_locked_vehicle_outcomes.npz'));fixed=f['fixed_0']
            for name in [locks['primary'],locks['protected'],'old38']:
                arrays=[f[k] for k in f if k.startswith(name+'_')];a=np.mean([v.mean() for v in arrays]);v=p[p.policy.eq(name)].iloc[0]
                assert abs(a-v.unmet)<1e-5 and abs(np.mean([(a-fixed>.1).mean() for a in arrays])-v.harm01)<1e-10
            auditlog['wave1'][s]={'n_panels':fixed.shape[0],'unique_vehicle_slots':fixed.size,'positive_threshold_pass_count':int((p.gain_fixed>=.1).sum()),'max_gain_across_180':float(p.gain_fixed.max())}
    r=pd.read_csv(OUT/'replication_results.csv');detail=pd.read_csv(OUT/'replication_panels.csv.gz')
    for s,n in [('test',160),('stress',64)]:
        g=r[r.split.eq(s)];v=detail[detail.split.eq(s)]
        assert len(g)==11 and v.groupby('policy').size().eq(n).all() and g.violations.max()==0
        for label in g.policy:
            p=v[v.policy.eq(label)];t=g[g.policy.eq(label)].iloc[0]
            assert abs(p.unmet.mean()-t.unmet)<1e-10 and abs(p.harm01.mean()-t.harm01)<1e-10
        auditlog['wave2'][s]={'n_panels':n,'unique_vehicle_slots':n*1024,'positive_threshold_pass_count':int((g.gain_fixed>=.1).sum())}
    for file in ('asof_audit.csv','strong_forecast_comparison.csv','record_replay.csv','site_control.csv'):
        if (OUT/file).exists():auditlog[file+'_rows']=len(pd.read_csv(OUT/file))
    site=pd.read_csv(OUT/'site_control.csv');assert site.max_viol.max()==0 and np.allclose(site[site.family.eq('zero')].gain,0)
    if (OUT/'record_replay.csv').exists():
        rr=pd.read_csv(OUT/'record_replay.csv');assert len(rr)==84 and rr.violations.max()==0
        clock=pd.read_csv(OUT/'clock_agreement.csv');assert clock.iloc[:,-2:].to_numpy().max()==0
        rule()
    (OUT/'validation.json').write_text(json.dumps(auditlog,indent=2))
if __name__=='__main__':audit()
