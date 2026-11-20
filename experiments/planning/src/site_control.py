"""Closed-loop test of fixed and local predictors on the exact policy's paired simulator fleets."""
import argparse,ctypes,json,subprocess,multiprocessing as mp,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from banks4 import ROOT,SRC,WORK,IN,STAGES,COUNTS,NS,bank,theta
from evaluate4 import ci
from sites import SITES
KIND=('fixed_median','site_median','fixed_prob','site_prob'); ALPHA=(.05,.15,.30)
SPECS=[(-1,0,0.)]+[(s,k,a) for s in range(2) for k in range(4) for a in ALPHA]
def compile_solver():
    s=(SRC/'dispatch_generated.cpp').read_text()
    for a,b in [('void replay_extended(','void replay_site('),('pars+5*a','pars+7*a'),('i*11','i*27'),('11*i','27*i'),('r[2]*exp(u[0])','((1.-u[6])*r[2]+u[6]*r[11+2*int(u[5])])*exp(u[0])'),('r[4]*exp(u[1])','((1.-u[6])*r[4]+u[6]*r[12+2*int(u[5])])*exp(u[1])')]:
        assert a in s;s=s.replace(a,b)
    (WORK/'site_solver.cpp').write_text(s);subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(WORK/'site_solver.cpp'),'-o',str(WORK/'site_solver.so')],check=True)
def init(stage):
    global native,table,mx,actions,views
    bank.init(IN/'calibration.csv');native=ctypes.CDLL(str(WORK/'site_solver.so'));p=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    native.replay_site.argtypes=[p,ctypes.c_int,p,ctypes.c_int,p];native.replay_site.restype=None
    table=np.load(IN/'past_site_profiles.npz')['table'];table[...,0]/=5
    name=json.loads((ROOT/'locks'/'policies.json').read_text())['primary']
    with np.load(WORK/(stage+'_decisions.npz')) as f:views,actions=f[name][0]
    mx=STAGES.index(stage)
def work(g):
    stress=mx==4;types=bank.REF if mx>=3 else bank.ID;n=16;total=np.zeros((len(SPECS),6));maxerr=0.
    order=np.random.default_rng([NS,mx,g,99]).permutation(8)
    with np.load(WORK/STAGES[mx]/f'{g:04}.npz') as f:xb=f['x'];yb=f['y']
    for pos,j in enumerate(order):
        rng=np.random.default_rng([NS,mx,g,int(j),0]);h,p=types[(g*8+j)%len(types)];sh,sp=rng.integers(1,4,2);reg=(g+j)%3
        hist=[bank.fleet(rng,h,p,sh,sp,reg,stress) for _ in range(7)];x,_,_=bank.signals(rng,hist,stress)
        np.testing.assert_allclose(x,xb[pos],rtol=1e-6,atol=1e-7);q=views[g,pos];a=actions[g,pos];par=theta(x,stress)[q,a].round(10)
        packed=np.ascontiguousarray([np.r_[par,max(s*4+k,0),w] for s,k,w in SPECS]);raw=np.empty((len(packed),6));case_sum=np.zeros_like(raw)
        for f in range(n):
            rr=np.random.default_rng([NS,mx,g,int(j),1,f]);day=bank.fleet(rr,h,p,sh,sp,reg,stress)
            clock=np.random.default_rng([774912,mx,g,int(j),f]);week=clock.integers(len(table));weekend=clock.integers(7)>=5
            cell=(day[:,0].astype(int)//36).clip(0,7)*2+weekend
            obs=table[week][:,cell,:].transpose(1,0,2).reshape(8,16)
            native.replay_site(np.ascontiguousarray(np.c_[day,obs]),8,packed,len(packed),raw);case_sum+=raw
        maxerr=max(maxerr,float(np.max(np.abs(case_sum[0]/n-yb[pos,q,a]))));total+=case_sum
    assert maxerr<1e-8,maxerr
    return g,total/(8*n)
def main():
    compile_solver();result=[];panels=[];locked={};lockpath=ROOT/'locks'/'control_forecast_weights.json'
    for split in ('dev','test','stress'):
        sz=COUNTS[STAGES.index(split)]
        with mp.get_context('fork').Pool(5,initializer=init,initargs=(split,)) as pool:
            z=np.stack([x[1] for x in sorted(pool.imap_unordered(work,range(sz)))])
        if split=='dev':
            for s,site in enumerate(SITES):
                options=[0]+[i for i,(st,k,w) in enumerate(SPECS) if st==s and k==3]
                ok=[i for i in options if ci(z[:,i,1]-z[:,0,1])[2]<=.02 and z[:,i,4].max()==0]
                locked[site]=min(ok,key=lambda i:z[:,i,0].mean())
            lockpath.write_text(json.dumps({site:{'arm':v,'weight':SPECS[v][2]} for site,v in locked.items()},indent=2))
        for i,(s,k,w) in enumerate(SPECS):
            for site in (SITES if i==0 else [SITES[s]]):
                result.append((split,site,KIND[k] if i else 'zero',w,locked[site]==i,*ci(z[:,0,0]-z[:,i,0]),*ci(z[:,i,1]-z[:,0,1]),z[:,i,0].mean(),z[:,i,4].max()))
                for g,m in enumerate(z[:,i]):panels.append((split,site,KIND[k] if i else 'zero',w,g,*m))
        for si,site in enumerate(SITES):
            for a in ALPHA:
                i=SPECS.index((si,3,a));j=SPECS.index((si,2,a))
                result.append((split,site,'site_prob_vs_fixed_prob',a,False,*ci(z[:,j,0]-z[:,i,0]),*ci(z[:,i,1]-z[:,j,1]),z[:,i,0].mean(),z[:,i,4].max()))
        print('verified paired closed loop',split,sz,flush=True)
    pd.DataFrame(result,columns='split site family weight locked gain lo hi extra_cost cost_lo cost_hi unmet max_viol'.split()).to_csv(ROOT/'results'/'site_control.csv',index=False)
    pd.DataFrame(panels,columns='split site family weight panel unmet cost met peak violations solves'.split()).to_csv(ROOT/'results'/'site_control_panels.csv.gz',index=False)
if __name__=='__main__':main()
