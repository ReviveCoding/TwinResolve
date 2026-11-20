"""Generate independent paired panels from seven preceding days. Evaluation size is locked separately."""
from pathlib import Path
import numpy as np, multiprocessing as mp, os, sys, json, hashlib
HOME=Path(__file__).resolve().parents[1]
LEG=HOME.parent/'twinresolve_next'
sys.path.insert(0,str(LEG/'src'))
import bank
NS=int.from_bytes(hashlib.sha256(b'TwinResolve/protocol/2026-11-20/v1').digest()[:4],'little')
def offer_starts(split,reg,n):
    return np.random.default_rng([NS,split,reg,95314]).integers(108,157,size=(n,8,2),dtype=np.int16)
def init(): bank.init(LEG/'input/calibration.csv')
def future_days(split, reg, g, j, h, p, sh, sp, regime):
    return [bank.fleet(np.random.default_rng([NS, split, reg, g, j, 1, k]),
                       h, p, sh, sp, regime, bool(reg)) for k in range(2)]

def heldout_days(reg, panel_index):
    split = 3
    panel_days = []
    for j in range(8):
        rng = np.random.default_rng([NS, split, reg, panel_index, j, 0])
        h, p = bank.REF[(8 * panel_index + j) % len(bank.REF)]
        sh, sp = rng.integers(1, 4, 2)
        panel_days.append(future_days(split, reg, panel_index, j, h, p, sh, sp, (panel_index + j) % 3))
    order = np.random.default_rng([NS, split, reg, panel_index, 99]).permutation(8)
    return np.stack(panel_days)[order]

def panel(task):
    split,reg,g=task
    worlds=bank.REF if split==3 else bank.ID
    xs=[];ys=[];starts=[]
    for j in range(8):
        rng=np.random.default_rng([NS,split,reg,g,j,0])
        h,p=worlds[(8*g+j)%len(worlds)]
        sh,sp=rng.integers(1,4,2);r=(g+j)%3
        hist=[bank.fleet(rng,h,p,sh,sp,r,bool(reg)) for _ in range(7)]
        x,_,_=bank.signals(rng,hist,bool(reg));xs.append(x)
        ys.append(future_days(split,reg,g,j,h,p,sh,sp,r))
        starts.append([0,0])
    order=np.random.default_rng([NS,split,reg,g,99]).permutation(8)
    return (np.stack(xs)[order],np.stack(ys)[order],np.array(starts)[order])
def run(split,reg,n):
    dest=HOME/'data'/f'cohort_{split}_{reg}.npz'
    if dest.exists():
        with np.load(dest) as f:
            if len(f['x'])==n:return
    with mp.get_context('fork').Pool(int(os.environ.get('WORKERS','4')),initializer=init) as pool:
        out=list(pool.imap(panel,[(split,reg,g) for g in range(n)],chunksize=4))
    x,y,st=map(np.stack,zip(*out));np.savez_compressed(dest,x=x.astype('f4'),day=y,start=offer_starts(split,reg,n))
    print(split,reg,len(x),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='setup':
        for s,n in [(1,256),(2,256),(0,1024)]:
            for r in (0,1):run(s,r,n)
    else:
        counts=json.loads((HOME/'data'/'size_lock.json').read_text())['panels']
        for r,n in enumerate(counts):run(3,r,n)
