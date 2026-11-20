"""Test continuous blending and the twelve original measured forecast components in closed loop."""
import sys,argparse,ctypes,subprocess,multiprocessing as mp,json
from pathlib import Path
import numpy as np
import pandas as pd
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('sample',type=Path);p.add_argument('work',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
sys.path.insert(0,str(a.source/'src'));import integration as ix,bank
from common import interval
specs=[(0,0,0,0)]+[(h,p,.25 if h else 0,.30 if p else 0) for h in range(4) for p in range(3) if h or p]
specs+=[(3,0,k,0) for k in [.05,.10,.5]]+[(0,2,0,k) for k in [.10,.60]]+[(3,2,h,p) for h in [.05,.10,.50] for p in [.1,.3,.6]]
def init():
 global native,table,coeff
 bank.init(a.sample);z=np.load(a.source/'inputs/cross_models.npz');table=z['table'];coeff=np.ascontiguousarray(z['coefficients'])
 native=ctypes.CDLL(str((a.work/'forecast.so').resolve()));ptr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
 native.replay_cross.argtypes=[ptr,ctypes.c_int,ptr,ctypes.c_int,ptr,ptr];native.replay_cross.restype=None
def panel(arg):
 split,g=arg;total=np.zeros((len(specs),6));namespace=90273511
 for j in range(8):
    rng=np.random.default_rng([namespace,split,g,j,0]);types=bank.ID if split==0 else bank.REF
    h,p=types[(8*g+j)%len(types)];sh,sp=rng.integers(1,4,2);reg=(g+j)%3
    hist=[bank.fleet(rng,h,p,sh,sp,reg,False) for _ in range(7)]
    _,par,_=bank.signals(rng,hist,False);theta=par[0,1,4];params=np.ascontiguousarray([np.r_[theta,spec] for spec in specs])
    for k in range(8 if split==0 else 16):
        rr=np.random.default_rng([namespace,split,g,j,1,k]);rows=bank.fleet(rr,h,p,sh,sp,reg,False);wd=rr.integers(7)
        ext=table[:,wd,rows[:,0].astype(int)%288,:].transpose(1,0,2).reshape(8,6)
        data=np.ascontiguousarray(np.c_[rows,ext]);out=np.empty((len(params),6))
        native.replay_cross(data,8,params,len(params),coeff,out);total+=out
        if not(g or j or k):np.testing.assert_allclose(bank.replay(rows,[theta])[0],out[0],atol=1e-9)
 return g,total/(8*(8 if split==0 else 16))
def main():
 ix.build_cross();s=(a.source/'src/dispatch_cross.cpp').read_text()
 for old,new in [('pars+7*a','pars+9*a'),('.75*dwell+.25*clamp','(1.-u[7])*dwell+u[7]*clamp'),('.75*demand+.25*clamp','(1.-u[7])*demand+u[7]*clamp'),('.7*eff+.3*clamp','(1.-u[8])*eff+u[8]*clamp')]:
    assert s.count(old)==1;s=s.replace(old,new)
 cpp=a.work/'forecast.cpp';cpp.write_text(s);subprocess.run(['g++','-O3','-shared','-fPIC','-std=c++17',str(cpp),'-o',str(a.work/'forecast.so')],check=True)
 rows=[];contr=[]
 with mp.get_context('fork').Pool(4,initializer=init) as pool:
    for split,n in [(0,48),(1,64)]:
        z=np.stack([v for _,v in sorted(pool.imap_unordered(panel,[(split,g) for g in range(n)]))])
        if not split:
            valid=[i for i in range(len(specs)) if interval(z[:,i,1]-z[:,0,1])[2]<=.02];best=min(valid,key=lambda i:z[:,i,0].mean())
            (a.out/'forecast_dev_lock.json').write_text(json.dumps({'winner':best,'spec':specs[best],'n':n,'rule':'minimum development unmet among cost-eligible arms, including original'}))
        for i,spec in enumerate(specs):
            for g,val in enumerate(z[:,i]):rows.append((split,g,i,*spec,*val))
        for i,j in [(i,0) for i in range(len(specs))]+[(9,3),(9,6),(11,10)]:
            contr.append((split,i,j,i==best,*interval(z[:,j,0]-z[:,i,0]),*interval(z[:,i,1]-z[:,j,1])))
 pd.DataFrame(rows,columns='test panel arm H P weight_H weight_P unmet cost met peak violations solves'.split()).to_csv(a.out/'forecast_control_panels.csv.gz',index=False)
 pd.DataFrame(contr,columns='test arm baseline dev_winner gain lo hi extra_cost costlo costhi'.split()).to_csv(a.out/'forecast_control.csv',index=False)
if __name__=='__main__':main()
