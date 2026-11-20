"""Change the forecast horizon without altering the evaluation horizon or future information."""
import ctypes
import json
import multiprocessing as mp
import subprocess
import sys
import numpy as np
import pandas as pd
import continuity,reserve,simulate,control
from simulate import bank,score
from score import ci
from setup_kernel import ROOT,OLD

NS=41285717
HOURS=[2,4,6,8]
PROFILES=[(1,1,1),(.72,.72,.72),(.55,1.10,1.30),(.40,.94,1.35)]
GRID=[(h,i) for h in HOURS for i in range(len(PROFILES))]
REFS={'v2_selective':4,'matched_joint':-2,'uniform':-1,'stage4_locked':6}

def build():
    source=(ROOT/'src/continuity_kernel.cpp').read_text()
    assert source.count('H=48,')==1
    for h in HOURS:
        so=str(ROOT/'cache'/f'horizon{h}.so')
        subprocess.run(['g++','-x','c++','-std=c++17','-O3','-shared','-fPIC','-','-o',so],input=source.replace('H=48,',f'H={12*h},'),text=True,check=True)

def init(cal):
    global libs
    simulate.init(cal);libs={}
    for h in HOURS:
        lib=ctypes.CDLL(str(ROOT/'cache'/f'horizon{h}.so'))
        lib.replay_study.argtypes=simulate.lib.replay_study.argtypes;lib.replay_study.restype=None;libs[h]=lib

def work(task):
    part,g,params,meta=task;code,_,futures=reserve.SETS[part];cases=[]
    for j in range(8):
        specs=[]
        for t,jt,ut in params[j]:
            specs.extend([[*t,1,0,0,*t[:2],0,*profile,0] for profile in PROFILES])
            specs.extend([[*v,0,0,0,*v[:2],0,1,1,1,0] for v in (jt,ut)])
        array,idx=np.unique(np.round(specs,10),axis=0,return_inverse=True)
        total=0
        for f in range(futures):
            rng=np.random.default_rng([NS,code,g,j,1,f]);rows=bank.fleet(rng,*meta[j],part=='stress');dow=rng.integers(7);out=[];refs=None
            for h in HOURS:
                simulate.lib=libs[h]
                result=score(rows,array,dow)
                assert result[:,4].max()==0
                o=result[idx,:6].reshape(3,len(PROFILES)+2,6).mean(0)
                out.extend(o[:len(PROFILES)])
                if h==4:refs=o[-2:]
            total+=np.vstack([out,refs])
        cases.append(total/futures)
    return g,np.mean(cases,axis=0)

def gen(part,cal,models,lam):
    init(cal);reserve.NS=NS;P,X,meta=reserve.histories(part)
    n=len(X);g=np.arange(n)[:,None];j=np.arange(8)[None,:];vectors=[]
    for model in models:
        _,v,a=control.view_and_action(model,X,lam);joint=np.choose(a,[0,4,4,3])
        vectors.append(np.stack([P[g,j,v,1,a],P[g,j,v,1,joint],P[:,:,0,1,4]],axis=2))
    ps=np.stack(vectors,axis=2)
    with mp.get_context('fork').Pool(3,initializer=init,initargs=(cal,)) as pool:
        outcomes=sorted(pool.imap_unordered(work,[(part,i,ps[i],meta[i]) for i in range(n)]))
    y=np.stack([z for i,z in outcomes]);np.savez_compressed(ROOT/'inputs'/f'horizon_{part}.npz',scores=y);return y

def main(cal):
    build();data=control.read('train',OLD/'banks');models=[control.train(data,s) for s in control.SEEDS];lam=json.loads((OLD/'outputs/controller_lock.json').read_text())['lam']
    tune=gen('tune',cal,models,lam);opts=[]
    for i in range(len(GRID)):
        refs=[j for k,j in REFS.items() if k!='stage4_locked']
        gain=min((tune[:,j,0]-tune[:,i,0]).mean() for j in refs);cost=max(ci(tune[:,i,1]-tune[:,j,1])[-1] for j in refs);opts.append((i,gain,cost))
    ok=[v for v in opts if v[-1]<=.019];idx=max(ok,key=lambda r:r[1])[0] if ok else 6
    (ROOT/'locks/horizon_winner.json').write_text(json.dumps(dict(index=idx,grid=GRID[idx],eligible=len(ok),development=opts),indent=2));records=[]
    for part in ['confirm','stress']:
        z=gen(part,cal,models,lam)
        for i,(h,m) in enumerate(GRID):
            for ref,j in REFS.items():
                a,b=z[:,i],z[:,j];e=ci(b[:,0]-a[:,0]);c=ci(a[:,1]-b[:,1]);p=ci(a[:,3]-b[:,3])
                records.append([part,i,i==idx,h,m,ref,*e,100*e[0]/b[:,0].mean(),*c,a[:,0].mean(),b[:,0].mean(),a[:,4].max(),(a[:,2]-b[:,2]).mean(),*p,a[:,5].mean(),bool(e[0]>=.1 and e[1]>0 and c[2]<=.02 and a[:,4].max()==0)])
    pd.DataFrame(records,columns='split index locked h tariff_profile reference gain lo hi pct cost_add cost_lo cost_hi unmet baseline_unmet violations met_fraction_change peak_add_kW peak_lo peak_hi solves pass_gate'.split()).to_csv(ROOT/'results/horizon.csv',index=False)

if __name__=='__main__':main(sys.argv[1])
