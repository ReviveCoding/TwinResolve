"""Execute free-form generated tool plans against the prepared independent local state machine."""
import json,sys
import pandas as pd
import numpy as np
from setup_kernel import ROOT
from tool_tasks import R as SRC,pass_program
from score import ci

R=ROOT/'cache/open_tools'
def prepare():
    R.mkdir(exist_ok=True);df=pd.read_csv(SRC/'fixtures.csv').query("cut=='test'").reset_index(drop=True)
    for i,r in enumerate(df.itertuples()):
        case=f'C{i+10}';rul={'budget':'No measurements or repairs are authorized. Verify the record.',
        'observe':f'Read sensor {r.view}, then verify.', 'apply':f'Apply authorized repair {r.act}, then verify.',
        'audit':f'Propose repair {r.act} without applying it, then verify.'}[r.kind]
        s='<|im_start|>user\nYou operate a local EV simulator. Return only a JSON array of tool calls as arrays [tool,case,integer]. Valid tool names are read, apply, propose, verify. For verify use argument 0. For the other tools use the requested number. The case code is a string.\n'+f'Case {case}. Observation budget {r.budget}. {rul}'+ '\n/no_think<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
        (R/f'{i}.txt').write_text(s)
    df.to_csv(R/'fixtures.csv',index=False)

def validate(raw,r,i):
    text=raw.strip()
    if text.startswith('```') and text.endswith('```'):text='\n'.join(text.splitlines()[1:-1]).strip()
    try:records=json.loads(text)
    except (ValueError,TypeError):return False,'parse',0,0
    if not isinstance(records,list) or not 1<=len(records)<=4:return False,'schema_or_length',0,0
    names=[];reads=0;cid=f'C{i+10}'
    for step in records:
        if not isinstance(step,list) or len(step)!=3:return False,'schema',len(names),reads
        tool,case,arg=step
        if case!=cid:return False,'case',len(names),reads
        if tool not in ('read','apply','propose','verify') or type(arg) is not int:return False,'tool_or_argument',len(names),reads
        if (tool=='verify' and arg!=0) or (tool=='read' and arg not in [1,2]) or (tool in ['apply','propose'] and arg not in [1,2,3]):return False,'argument',len(names),reads
        if names and names[-1]=='verify':return False,'after_verification',len(names),reads
        if tool=='read':reads+=1
        names.append(('read_sensor' if tool=='read' else tool)+('' if tool=='verify' else str(arg)))
    if reads>r.budget:return False,'budget',len(names),reads
    good=pass_program(r.kind,r.budget,r.view,r.act,','.join(names)) and names[-1]=='verify'
    return good,('pass' if good else 'final_state'),len(names),reads

def grade():
    df=pd.read_csv(R/'fixtures.csv');o=pd.read_csv(R/'timing.csv');assert o['index'].nunique()==len(df)==24
    rows=[]
    for i,r in enumerate(df.itertuples()):
        raw=(R/f'{i}.out').read_text();good,cause,calls,reads=validate(raw,r,i)
        gold=r.option_A if r.y==1 else r.option_B
        ctl=[[('read' if a.startswith('read_sensor') else a[:-1] if a!='verify' else 'verify'),f'C{i+10}',int(a[-1]) if a!='verify' else 0] for a in gold.split(',')]
        assert validate(json.dumps(ctl),r,i)[0]
        rows.append([i,r.kind,good,cause,calls,reads,raw])
    p=pd.DataFrame(rows,columns='task kind pass reason calls reads generated_plan'.split()).merge(o,left_on='task',right_on='index')
    p.to_csv(ROOT/'results/open_tool_cases.csv',index=False)
    from scipy.stats import binomtest
    exact=binomtest(int(p['pass'].sum()),len(p)).proportion_ci(confidence_level=.95,method='exact')
    (ROOT/'results/open_tool_summary.json').write_text(json.dumps(dict(cases=len(p),passes=int(p['pass'].sum()),scripted_passes=len(df),valid_json=int((p.reason!='parse').sum()),budget_errors=int((p.reason=='budget').sum()),outputs_tokens=int(p.generated_tokens.sum()),rate=ci(p['pass'].astype(float)).tolist(),binomial_exact_95=[exact.low,exact.high],failure_counts=p.reason.value_counts().to_dict(),scoring='constrained local executor, unconstrained greedy output, one attempt per task'),indent=2))
if __name__=='__main__':grade() if len(sys.argv)>1 else prepare()
