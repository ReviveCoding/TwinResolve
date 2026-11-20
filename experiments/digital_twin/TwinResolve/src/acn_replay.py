"""Evaluate the frozen per-case choices in the upstream continuous ACN-Sim battery."""
import ctypes
import functools
import json
import multiprocessing as mp
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import experiment as exp

def init():
    global Battery,selected
    exp.init_worker()
    ptr=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    exp.native.check_plan.argtypes=[ptr,ctypes.c_int,ctypes.c_int,ptr]
    try:
        from acnportal.acnsim.models.battery import Linear2StageBattery
    except ImportError:
        # Upstream source at pinned commit. pip's vendored pkg_resources is used only for legacy version metadata.
        sys.path.insert(0,str(exp.ROOT/'cache'))
        try:import pkg_resources
        except ImportError:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                from pip._vendor import pkg_resources
            sys.modules.setdefault('pkg_resources',pkg_resources)
        from acnref.acnsim.models.battery import Linear2StageBattery
    Battery=Linear2StageBattery
    selected=pd.read_csv(exp.ROOT/'results/sim_cases.csv.gz')
    selected=selected[(selected.split=='ood')].set_index(['group','case']).sort_index()

def upstream_day(r,theta):
    n=len(r);a=r[:,0].astype(int);end=r[:,1].astype(int);dwell=r[:,2]*np.exp(theta[0])
    dem=r[:,4]*np.exp(theta[1]);eff=np.clip(.9*np.exp(theta[2]),.28,1)
    energy=np.zeros(n);state=np.zeros((n,4));cost=0.;peak=0.;violation=0
    cars=[]
    for z in r:
        capacity=z[3]/(1-z[9])
        cars.append(Battery(capacity,capacity*z[9],z[6]*208/1000,transition_soc=z[7],noise_level=0))
    last=-10;current=np.zeros((n,3),int);intervals=set(a.tolist()+end.tolist())
    for t in range(a.min(),end.max()):
        if t-last>=3 or t in intervals:
            last=t;jobs=[];active=[];current[:]=0
            for i in range(n):
                if t<a[i] or t>=end[i]:continue
                rem=max(0.,dem[i]-energy[i])
                if rem<.025:continue
                left=max(3,int(np.floor(dwell[i]+.5))-(t-a[i]));deadline=min(48,left)
                u=min(4*deadline,int(np.ceil(rem*min(1.,48/left)/(eff*(8*208/12000))-1e-8)))
                if u:
                    active.append(i);jobs.append([deadline,u,min(4,max(1,int(np.floor(r[i,5]/8+.5)))),int(r[i,10])])
            if jobs:
                out=np.zeros(2+3*len(jobs),np.int32)
                exp.native.check_plan(np.array(jobs,dtype=np.int32),len(jobs),t,out)
                current[active]=out[2:].reshape(len(jobs),3)
        pilot=current[:,t-last]*8;state[:,1:]=state[:,:-1].copy();state[:,0]=pilot
        kwh=0
        for i in np.flatnonzero((t>=a)&(t<end)):
            applied=float(state[i,:1+int(r[i,8])].min())
            draw=cars[i].charge(applied,208,5)*208/12000
            energy[i]+=draw;kwh+=draw
        hr=(t%288)//12;fee=.36 if 16<=hr<21 else (.09 if 10<=hr<15 else .18)
        cost+=kwh*fee;peak=max(peak,12*kwh)
        violation+=int(pilot.sum()>64 or any(pilot[r[:,10]==ph].sum()>32 for ph in range(3)))
    gap=np.maximum(0,r[:,3]-energy)
    return [gap.mean(),cost/n,(gap<=.5).mean(),peak,violation]

def group(g):
    rng=np.random.default_rng(np.random.SeedSequence([20261119,list(exp.SPLITS).index('ood'),g]))
    cases=[]
    for j in range(8):
        h,p=exp.REF[(g*8+j)%3];sh,sp=rng.integers(1,4,2)
        hist=[exp.day(rng,h,p,sh,sp) for _ in range(7)]
        query=exp.day(rng,h,p,sh,sp);obs=exp.support_signals(rng,hist)
        cases.append((query,obs))
    order=rng.permutation(8);rows=[]
    for j,old in enumerate(order):
        query,obs=cases[old];cache={}
        for a in selected.loc[[(g,j)]].itertuples():
            k=(a.probe,a.action)
            if k not in cache:
                theta=exp.offsets(obs[k[0]][1],*exp.ACTIONS[k[1]])
                cache[k]=upstream_day(query,theta)
            rows.append([a.seed,g,j,a.arm,*cache[k]])
    return rows

if __name__=='__main__':
    exp.compile_native()
    with mp.get_context('fork').Pool(6,initializer=init) as pool:
        rows=[r for gs in pool.map(group,range(64),chunksize=1) for r in gs]
    d=pd.DataFrame(rows,columns=['seed','group','case','arm','unmet','cost','fulfill','peak','violations'])
    d.to_csv(exp.ROOT/'results/acn_official_cases.csv.gz',index=False)
    g=d.groupby(['group','arm']).mean(numeric_only=True)
    s=g.xs('TwinResolve',level='arm');j=g.xs('same_info_joint',level='arm')
    out={'reference':'upstream acnportal Linear2StageBattery, continuous, no noise; frozen decisions',
         'delta':exp.bootstrap((j.unmet-s.unmet).to_numpy()),'cost_increase':exp.bootstrap((s.cost-j.cost).to_numpy()),'violations':int(d.violations.sum()),'means':d.groupby('arm')[['unmet','cost','fulfill','peak']].mean().to_dict('index')}
    (exp.ROOT/'results/acn_official.json').write_text(json.dumps(out,indent=2))
