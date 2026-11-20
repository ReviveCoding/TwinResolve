"""Secondary replay with a measured development-calibrated CPU budget, one resident CPU worker."""
import json
import time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import experiment as exp
from operations import Service

CLOCK=time.process_time_ns
MILLION=1_000_000


def run_head(view, action, deadline=None):
    nh,np_steps=exp.ACTIONS[action]
    th=np.zeros(3)
    target=view[[12,14,16]]
    for i in range(nh):
        if deadline is not None and CLOCK()>=deadline:return False
        th[:2]-=.047*(th[:2]-target[:2]+.12*th[:2])
    for i in range(np_steps):
        if deadline is not None and CLOCK()>=deadline:return False
        th[2]-=.047*(th[2]-target[2]+.12*th[2])
    # Same final head constraints as the frozen offline replay.
    np.clip(th,[-.7,-.6,-1.0],[.6,.6,.11])
    return True


def timed_plan(service,g):
    start=CLOCK()
    info=service.plan(g,1)
    return info,CLOCK()-start


def run():
    bank=np.load(exp.ROOT/'cache/paired_bank.npz');rows=[];calrows=[]
    for seed in exp.SEEDS:
        models=exp.build_policy(bank['train_x'],bank['train_y'],bank['train_l'],seed,bank['cal_x'],bank['cal_l'])
        service=Service(bank,models);service.features=bank['dev_x']
        for _ in range(3):timed_plan(service,0)
        std=[]
        for g in range(32):
            reps=[]
            for _ in range(3):
                start=CLOCK();rec=service.plan(g,1)
                # Reference full eight blocks and four requested observation lookups.
                ref=np.array(rec['probes'])
                for i in np.flatnonzero(ref==0)[:max(0,4-np.count_nonzero(ref))]:ref[i]=1
                for i in range(8):run_head(service.features[g,i,ref[i]],1+(i%2))
                reps.append(CLOCK()-start)
            std.append(np.median(reps))
        cap=int(1.25*np.percentile(std,95));calrows.append([seed,cap/MILLION])
        service.features=bank['ood_x']
        ran=[]
        for g in range(64):
            rec,decision_time=timed_plan(service,g);obs=rec['probes'];actions=np.asarray(rec['actions'])
            for arm in (['selective','joint'] if g%2==0 else ['joint','selective']):
                requested=np.where((actions==1)|(actions==2),4,actions) if arm=='joint' else actions
                done=[];dropped=0
                start=CLOCK();deadline=start+max(0,cap-decision_time)
                for i,a in enumerate(requested):
                    ok=not a or (CLOCK()<deadline and run_head(service.features[g,i,obs[i]],int(a),deadline))
                    done.append(int(a) if ok else 0);dropped+=int(bool(a) and not ok)
                elapsed=(decision_time+CLOCK()-start)/MILLION
                result=bank['ood_y'][g,np.arange(8),obs,done].mean(0)
                rows.append([seed,g,arm,cap/MILLION,decision_time/MILLION,elapsed,dropped,result[0],result[1],result[4]])
    df=pd.DataFrame(rows,columns=['seed','group','arm','cap_cpu_ms','proposal_cpu_ms','total_cpu_ms','repairs_skipped','unmet_kwh','cost_usd','violations'])
    df.to_csv(exp.ROOT/'results/timed_repair_panels.csv',index=False)
    out=df.groupby(['group','arm']).mean(numeric_only=True)
    s=out.xs('selective',level='arm');j=out.xs('joint',level='arm')
    result={'clock':'process CPU; fixed input feature stores and resident numerical models; evaluation replay excluded',
            'development_caps_ms':calrows,
            'delta':exp.bootstrap((j.unmet_kwh-s.unmet_kwh).to_numpy()),
            'cost_increase':exp.bootstrap((s.cost_usd-j.cost_usd).to_numpy()),
            'skips':df.groupby('arm').repairs_skipped.sum().to_dict(),
            'overrun_panels':int((df.total_cpu_ms>df.cap_cpu_ms).sum()),
            'proposal_alone_over_cap':int((df.proposal_cpu_ms>df.cap_cpu_ms).sum()),
            'max_overrun_ms':max(0.,float((df.total_cpu_ms-df.cap_cpu_ms).max()))}
    (exp.ROOT/'results/timed_repair.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    with threadpool_limits(limits=1):run()
