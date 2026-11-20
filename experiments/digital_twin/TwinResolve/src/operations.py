"""Serve a frozen numerical policy and verify four operator workflows per held-out panel."""
import hashlib
import json
import time
from functools import lru_cache

from fastapi import FastAPI
from fastapi.testclient import TestClient
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import experiment as exp


class Service:
    def __init__(self, bank, models):
        self.features = bank['ood_x']
        self.predictors, _, self.probe_value, _, _ = models

    def plan(self, group, budget):
        features = self.features[group]
        base = features[:, 0]
        value = np.stack([m.predict(base) for m in self.probe_value],axis=1)
        observations = np.zeros(8,dtype=int)
        best = value.max(1)
        if budget:
            for case in np.argsort(-best)[:4]:
                if best[case] > 0:
                    observations[case] = 1 + np.argmax(value[case])
        gains = np.zeros((8,4))
        for view in np.unique(observations):
            idx = np.flatnonzero(observations==view)
            visible = features[idx,view]
            for a, model in enumerate(self.predictors[view],1):
                gains[idx,a] = model.predict(visible)
        actions = exp.allocate(gains,8*budget)
        return {'group':int(group),'budget':int(budget),'probes':observations.tolist(),'actions':actions.tolist()}

    def evidence(self, group, case, view):
        features = self.features[group,case,view]
        payload = np.ascontiguousarray(features,dtype='<f8').tobytes()
        return hashlib.sha256(f'{group}|{case}|{view}|'.encode()+payload).hexdigest()[:16]


@lru_cache
def initialize():
    bank = np.load(exp.ROOT/'cache/paired_bank.npz')
    file = exp.ROOT/'cache/operations_policy_seed17.joblib'
    if file.exists():
        models=joblib.load(file)
    else:
        models=exp.build_policy(bank['train_x'],bank['train_y'],bank['train_l'],17,bank['cal_x'],bank['cal_l'])
        joblib.dump(models,file)
    return Service(bank,models)


app=FastAPI()

@app.get('/panels/{group}')
def endpoint(group:int,budget:int=1):
    from fastapi import HTTPException
    if group<0 or group>=64 or budget not in (0,1):raise HTTPException(422,'panel or budget outside test fixture')
    return initialize().plan(group,budget)


def verify(events, approved, task, evidence, group, case):
    """Verifier holds canonical evidence/targets, independent of the scripted executor."""
    if len(events)>6 or not events:return 'call_budget'
    types=[e['tool'] for e in events]
    expected=['read']
    p, a = approved
    if p:expected.append('observe')
    if task in ('repair','joint') and a:expected.append('repair')
    if task=='audit' and a:expected.append('propose')
    expected+=['verify','report']
    if types!=expected:return 'transition'
    if any((e['group'],e['case'])!=(group,case) for e in events):return 'identity'
    if any(e.get('view')!=p for e in events if e['tool']=='observe'):return 'observation'
    effective=4 if task=='joint' and a in (1,2) else a
    if any(e.get('action')!=effective for e in events if e['tool'] in ('repair','propose','verify','report')):return 'action'
    if any(e.get('evidence')!=evidence for e in events if e['tool'] in ('verify','report')):return 'evidence'
    return 'pass'


def scripted(service, group, case, task, approved):
    plan=approved
    p,a = plan['probes'][case],plan['actions'][case]
    effective=4 if task=='joint' and a in (1,2) else a
    receipt=service.evidence(group,case,p)
    def ev(tool,**fields):return {'group':group,'case':case,'tool':tool,**fields}
    out=[ev('read')]
    if p:out.append(ev('observe',view=p))
    if task in ('repair','joint') and a:out.append(ev('repair',action=effective))
    if task=='audit' and a:out.append(ev('propose',action=effective))
    out.extend([ev('verify',action=effective,evidence=receipt),ev('report',action=effective,evidence=receipt)])
    return out


def run():
    service=initialize()
    rows=[];latency=[];mismatches=0;tp=0
    cases=pd.read_csv(exp.ROOT/'results/sim_cases.csv.gz')
    locked=cases[(cases.seed==17)&(cases.split=='ood')&(cases.arm=='TwinResolve')].set_index(['group','case']).sort_index()
    kinds=['repair','joint','audit','no_budget']
    with TestClient(app) as client:
        for g in range(64):
            registry={}
            for b in (0,1):
                start=time.perf_counter_ns();direct=service.plan(g,b);direct_ms=(time.perf_counter_ns()-start)/1e6
                start=time.perf_counter_ns();r=client.get(f'/panels/{g}',params={'budget':b});r.raise_for_status()
                api_ms=(time.perf_counter_ns()-start)/1e6
                if direct!=r.json():mismatches+=1
                latency.append([g,b,direct_ms,api_ms]);registry[b]=direct
            for j in range(8):
                held=locked.loc[g,j]
                if registry[1]['probes'][j]!=held.probe or registry[1]['actions'][j]!=held.action:tp+=1
            for case,task in enumerate(kinds):
                b=int(task!='no_budget');plan=registry[b]
                canonical=locked.loc[g,case]
                expected=(int(canonical.probe), int(canonical.action)) if b else (0,0)
                receipt=service.evidence(g,case,expected[0])
                events=scripted(service,g,case,task,plan)
                variants={'scripted':events, 'wrong_case':[dict(e,case=(case+1)%8) for e in events],
                          'omitted_verification':[e for e in events if e['tool']!='verify'],
                          'wrong_evidence':[dict(e,evidence='invalid') if e['tool']=='report' else e for e in events],
                          'call_overrun':events+[events[-1]]*(7-len(events))}
                for name,trace in variants.items():
                    rows.append([g,case,task,name,len(trace),verify(trace,expected,task,receipt,g,case)])
    df=pd.DataFrame(rows,columns=['group','case','task','controller','calls','verdict'])
    df.to_csv(exp.ROOT/'results/tool_verifier_cases.csv.gz',index=False)
    l=pd.DataFrame(latency,columns=['group','budget','batch_ms','inprocess_api_ms'])
    l.to_csv(exp.ROOT/'results/api_latency.csv',index=False)
    obj={'panel_budget_pairs':len(l),'batch_http_mismatches':mismatches,
         'frozen_case_decision_mismatches':tp,'cases_checked':512,
         'locked_workflows':256,'language_models_executed':0,
         'verdicts':df.groupby(['controller','verdict']).size().to_dict(),
         'p50_ms':l[['batch_ms','inprocess_api_ms']].median().to_dict(),'p95_ms':l[['batch_ms','inprocess_api_ms']].quantile(.95).to_dict()}
    obj['verdicts']={str(k):int(v) for k,v in obj['verdicts'].items()}
    (exp.ROOT/'results/tool_service.json').write_text(json.dumps(obj,indent=2))
    assert tp==mismatches==0 and (df[df.controller=='scripted'].verdict=='pass').all()
    assert (df[df.controller!='scripted'].verdict!='pass').all()


if __name__=='__main__':
    with threadpool_limits(limits=1):run()
