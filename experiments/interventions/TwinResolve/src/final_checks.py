"""Machine-check all experiment denominators and cross-file claims before release."""
import json,os
from pathlib import Path
import numpy as np,pandas as pd
from setup_kernel import ROOT
R=ROOT/'results'
def load(k):return pd.read_csv(R/(k+'.csv'))
def main():
    logs={}
    count={'core':26624,'reserve':18432,'dispatch':18432,'continuity':18432,'horizon':18432,'acquisition':12288,'vehicle_audit':6144}
    assert sum(count.values())==118784
    logs['unique_simulated_future_fleet_days_by_family']=count
    logs['confirmation_fleet_days_excluding_tail_audit']=16384+4*12288+8192
    for name,expected in [('reserve_grid',46),('dispatch_grid',30),('continuity',21),('horizon',16)]:
        a=load(name);assert a['index'].nunique()==expected and a.violations.max()==0 and a[a.locked]['index'].nunique()==1
        d=a[a.locked & a.split.eq('confirm')];logs[name]={'grid':expected,'locked':int(d.iloc[0]['index']),'pass':dict(zip(d.reference,map(bool,d.pass_gate)))}
    h=load('horizon');z=h[h.locked & h.split.eq('confirm')].set_index('reference');assert z.loc['uniform','pass_gate'] and not z.loc['v2_selective','pass_gate'] and not z.loc['matched_joint','pass_gate']
    assert (load('energy_identity').max_abs_error<1e-7).all()
    ta=load('final_vehicle_tails').pivot(index='reference',columns='metric',values='estimate');np.testing.assert_allclose(ta.gain,ta.recovered-ta.displaced,atol=1e-9)
    s=load('field_replay');assert len(s)==36 and (s.sessions==1310).all() and s.violations.max()==0
    for name,oracle in [('human_training',18),('tool_sft',9),('full_sft',9)]:
        f=load(name);k=next(c for c in ('trained_tokens','nonpadding_tokens','nonpadding_tokens_with_prompt') if c in f);assert len(f)==oracle and f[k].eq(524288).all()
    rr=load('revised_sft_training');assert len(rr)==9 and rr.tokens.eq(524288).all() and rr[rr.curriculum.eq('value')].prompt_TV.min()>.02
    rc=load('revised_sft_confirmation');assert len(rc)==10 and rc.tasks.eq(32).all()
    a=load('visual_cases');assert len(a)==96 and a.groupby('task').route.nunique().eq(2).all() and a.groupby('route').size().eq(48).all() and a.retries.eq(0).all()
    o=load('open_tool_cases');assert len(o)==24 and o.task.nunique()==24
    b=load('controlled_cpu_serving');assert len(b)==64 and len(b[['rep','shared','hot','con']].drop_duplicates())==16 and b.logit_difference.notna().all()
    for f in ('context_arrivals','latent_physics','tool_workflows'):assert len(load(f))>0
    for p in ['horizon','continuity','dispatch_refinement','refinement','protocol']:
        import hashlib
        digest=hashlib.sha256((ROOT/'locks'/(p+'.json')).read_bytes()).hexdigest();assert (ROOT/'locks'/(p+'.sha256')).read_text().split()[0]==digest
    logs['official_forward_counts']={'Qwen3-4B_human_orders':len(load('qwen_timing')),'Qwen3-4B_locked_two_choice_tasks':24,'Qwen3-4B_open_generation':len(o),'Qwen3-VL-2B_API_and_UI':len(a),'CPU_serving_requests':len(b)}
    logs['source_table_rows']={p.stem:len(pd.read_csv(p)) for p in sorted(R.glob('*.csv'))}
    (R/'release_checks.json').write_text(json.dumps(logs,indent=2))
if __name__=='__main__':main()
