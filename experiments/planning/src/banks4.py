"""All query views and all repair actions on paired fleets. No outcomes in the query feature tensor."""
import argparse, ctypes, json, subprocess, multiprocessing as mp, time
from pathlib import Path
import numpy as np
import bank
ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'src'; IN=ROOT/'input'; WORK=ROOT/'work'; NS=31956047
LOCK=json.loads((IN/'expanded_lock.json').read_text()); NAMES=LOCK['names']
SCALE=np.array([LOCK['coefficients'][s] for s in NAMES]); FIX=NAMES.index('H@0.735')
MENU26=np.array([i for i,n in enumerate(NAMES) if n.split('@')[0] not in ('P','L','D_L')])
STAGES=('train','dev','cal','test','stress'); COUNTS=(256,64,64,160,48)
def build():
    bank.build()
    original=(SRC/'dispatch_generated.cpp').read_text()
    target='double*o=output+6*a;'
    assert original.count(target)==1
    cpp=original.replace('void replay_extended(', 'void replay_detail(').replace(target,'double*o=output+(6+n)*a;for(int j=0;j<n;j++)o[6+j]=max(0.,rows[11*j+3]-energy[j]);')
    (WORK/'detail.cpp').write_text(cpp)
    subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(WORK/'detail.cpp'),'-o',str(WORK/'detail.so')],check=True)
def init():
    global native
    bank.init(IN/'calibration.csv');native=ctypes.CDLL(str(WORK/'detail.so'))
    pt=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    native.replay_detail.argtypes=[pt,ctypes.c_int,pt,ctypes.c_int,pt];native.replay_detail.restype=None
def theta(x,stress):
    temp=np.stack([.55*x[...,6]+.45*x[...,5],.55*x[...,9]+.45*x[...,10],np.log(np.clip(x[...,16]/.9,.33,1.12)),x[...,15]],axis=-1)
    coef=np.clip(temp[...,None,:]*SCALE,[-.7,-.6,-1,0],[.6,.6,.11,3])
    return np.concatenate([coef,np.full((*coef.shape[:-1],1),stress)],axis=-1)
def task(t):
    z,g=t; stress=z==4; types=bank.REF if z>=3 else bank.ID
    X=[];Y=[];G=[];F=[]
    for j in range(8):
        rng=np.random.default_rng([NS,z,g,j,0]);h,p=types[(g*8+j)%len(types)];sh,sp=rng.integers(1,4,2);reg=(g+j)%3
        hist=[bank.fleet(rng,h,p,sh,sp,reg,stress) for _ in range(7)]
        x,old,_=bank.signals(rng,hist,stress);par=theta(x,stress)
        np.testing.assert_allclose(par[:,0],old[:,1,4],atol=1e-12)
        un,inv=np.unique(par.reshape(-1,5).round(10),axis=0,return_inverse=True);r=np.empty((len(un),14));obs=[]
        for k in range(16):
            day=bank.fleet(np.random.default_rng([NS,z,g,j,1,k]),h,p,sh,sp,reg,stress)
            native.replay_detail(np.ascontiguousarray(day),8,un,len(un),r)
            if g==j==k==0:np.testing.assert_allclose(r[:,:6],bank.replay(day,un),atol=1e-10)
            obs.append(r[inv].reshape(3,38,14))
        a=np.stack(obs)
        assert np.all(a[...,4]==0) and np.allclose(a[...,6:].mean(-1),a[...,0],atol=1e-9)
        X.append(x);Y.append(a[...,:6].mean(0));F.append(a[0,...,:2]);G.append(a[...,6:].transpose(1,2,0,3).astype('float32'))
    ix=np.random.default_rng([NS,z,g,99]).permutation(8)
    root=WORK/STAGES[z];root.mkdir(exist_ok=True)
    np.savez_compressed(root/f'{g:04}.npz',x=np.array(X)[ix].astype('float32'),y=np.array(Y)[ix],first=np.array(F)[ix],gap=np.array(G)[ix])
    return g
def read(stage,keys):
    files=sorted((WORK/stage).glob('*.npz'));assert len(files)==COUNTS[STAGES.index(stage)]
    d={k:[] for k in keys}
    for path in files:
        with np.load(path) as data:
            for k in keys:d[k].append(data[k])
    return {k:np.stack(v) for k,v in d.items()}
def main():
    p=argparse.ArgumentParser();p.add_argument('stages',nargs='+',choices=STAGES);p.add_argument('--workers',type=int,default=6);a=p.parse_args()
    WORK.mkdir(exist_ok=True);build()
    with mp.get_context('fork').Pool(a.workers,initializer=init) as pool:
        for stage in a.stages:
            z=STAGES.index(stage);t=time.perf_counter()
            jobs=[(z,g) for g in range(COUNTS[z]) if not (WORK/stage/f'{g:04}.npz').exists()]
            for _ in pool.imap_unordered(task,jobs):pass
            print(stage,COUNTS[z],round(time.perf_counter()-t,1),flush=True)
if __name__=='__main__':main()
