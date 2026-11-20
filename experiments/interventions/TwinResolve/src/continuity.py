"""Tariff-conditioned deadlines and charging continuity on independent paired panels."""
import ctypes
import itertools
import json
import multiprocessing as mp
import subprocess
import sys

import numpy as np
import pandas as pd
import dispatch_refinement as prev
import reserve
import simulate
from simulate import bank, score
from score import ci
from setup_kernel import ROOT, OLD
import control

NS = 28731952
PROFILES = [(1,1,1),(.75,1,1.10),(.55,1.10,1.30),(.45,1.20,1.50)]
GRIDS = [(profile, scope, order) for profile in range(4)
         for scope in ([0] if profile==0 else [0,1]) for order in range(3)]
REFS = {'v2_selective':0,'matched_joint':-2,'uniform':-1}

def build():
    source=(ROOT/'src/dispatch_study.cpp').read_text()
    pairs = [
        ('const double*u=pars+11*a;', 'const double*u=pars+15*a;'),
        ('double lag=u[3];', '''const int price_now=price(t);
                    const double ratio=u[price_now==9?11:(price_now==18?12:13)];
                    if(enable && ratio!=1.)left=max(3,int(round(dwell*exp(u[0])*ratio))-(t-int(r[0])));
                    double lag=u[3];'''),
        ('if(nj){Outcome choice=plan(js,nj,t);', '''if(nj){
                    if(u[14]>0.5) {
                        auto priority=[&](int id) {
                            if(u[14]<1.5)return memory[id][0]>0?1.:0.;
                            return min(amps[id][0],amps[id][1]);
                        };
                        stable_sort(js,js+nj,[&](const Job& a,const Job& b){
                            return priority(a.id)<priority(b.id);
                        });
                    }
                    Outcome choice=plan(js,nj,t);''')]
    for a,b in pairs:
        assert source.count(a)==1
        source=source.replace(a,b)
    target=ROOT/'src/continuity_kernel.cpp';target.write_text(source)
    subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(target),'-o',str(ROOT/'cache/continuity.so')],check=True)

def init(cal):
    simulate.init(cal)
    lib=ctypes.CDLL(str(ROOT/'cache/continuity.so'))
    lib.replay_study.argtypes=simulate.lib.replay_study.argtypes
    lib.replay_study.restype=None
    simulate.lib=lib

def work(task):
    part,g,params,meta=task;code,_,futures=reserve.SETS[part];cases=[]
    for j in range(8):
        specs=[]
        for t,jt,ut in params[j]:
            for profile,scope,order in GRIDS:
                specs.append([*t,scope,0,0,*t[:2],0,*PROFILES[profile],order])
            for v in [jt,ut]:
                specs.append([*v,0,0,0,*v[:2],0,1,1,1,0])
        array,idx=np.unique(np.round(specs,10),axis=0,return_inverse=True)
        total=0
        for f in range(futures):
            rng=np.random.default_rng([NS,code,g,j,1,f])
            rows=bank.fleet(rng,*meta[j],part=='stress')
            m=score(rows,array,rng.integers(7));assert m[:,4].max()==0
            total+=m[idx,:5].reshape(3,len(GRIDS)+2,5).mean(0)
        cases.append(total/futures)
    return g,np.mean(cases,axis=0)

def generate(part,cal,models,penalty):
    init(cal);reserve.NS=NS
    P,X,meta=reserve.histories(part);n=len(X);p=np.arange(n)[:,None];j=np.arange(8)[None,:];vectors=[]
    for model in models:
        _,v,a=control.view_and_action(model,X,penalty);joint=np.choose(a,[0,4,4,3])
        vectors.append(np.stack([P[p,j,v,1,a],P[p,j,v,1,joint],P[:,:,0,1,4]],axis=2))
    vectors=np.stack(vectors,axis=2)
    with mp.get_context('fork').Pool(3,initializer=init,initargs=(cal,)) as pool:
        items=[(part,i,vectors[i],meta[i]) for i in range(n)]
        out=sorted(pool.imap_unordered(work,items))
    y=np.stack([v for _,v in out])
    np.savez_compressed(ROOT/'inputs'/f'continuity_{part}.npz',scores=y)
    return y

def main(cal):
    build();train=control.read('train',OLD/'banks');models=[control.train(train,s) for s in control.SEEDS]
    lam=json.loads((OLD/'outputs/controller_lock.json').read_text())['lam']
    z=generate('tune',cal,models,lam);options=[]
    for i in range(len(GRIDS)):
        worst=min((z[:,j,0]-z[:,i,0]).mean() for j in REFS.values())
        cost=max(ci(z[:,i,1]-z[:,j,1])[-1] for j in REFS.values());options.append((i,worst,cost))
    eligible=[r for r in options if r[2]<=.019]
    sel=max(eligible,key=lambda r:r[1]) if eligible else min(options,key=lambda r:(r[2],-r[1]))
    (ROOT/'locks/continuity_winner.json').write_text(json.dumps(dict(index=sel[0],grid=GRIDS[sel[0]],eligible=len(eligible),fallback=not bool(eligible),development=options),indent=2))
    rows=[]
    for split in ['confirm','stress']:
        q=generate(split,cal,models,lam)
        for i,(profile,scope,order) in enumerate(GRIDS):
            for ref,j in REFS.items():
                a,b=q[:,i],q[:,j];gain=ci(b[:,0]-a[:,0]);cost=ci(a[:,1]-b[:,1]);peak=ci(a[:,3]-b[:,3])
                rows.append([split,i,i==sel[0],profile,scope,order,ref,*gain,100*gain[0]/b[:,0].mean(),*cost,a[:,0].mean(),b[:,0].mean(),a[:,4].max(),(a[:,2]-b[:,2]).mean(),*peak,gain[0]>=.1 and gain[1]>0 and cost[-1]<=.02 and a[:,4].max()==0])
    pd.DataFrame(rows,columns='split index locked tariff_profile intensity_gate continuity_priority reference gain lo hi pct cost_add cost_lo cost_hi unmet baseline_unmet violations met_fraction_change peak_add_kW peak_lo peak_hi pass_gate'.split()).to_csv(ROOT/'results/continuity.csv',index=False)

if __name__=='__main__':main(sys.argv[1])
