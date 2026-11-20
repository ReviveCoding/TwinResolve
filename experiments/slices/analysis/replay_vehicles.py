"""Rebuild registered vehicle outcomes. Reuses the frozen dispatch solvers and verifies every panel."""
import argparse
import os
from pathlib import Path
import sys
import json
import multiprocessing as mp
import time
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('--project', type=Path, required=True)
parser.add_argument('--work', type=Path, required=True)
parser.add_argument('--workers', type=int, default=5)
opt = parser.parse_args()
root = opt.project.resolve()
out = opt.work.resolve()
out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root/'src'))
import integrated as it
import grouped_fleet as grouped
import fleet_batch as fleet
import native
import legacy_timing as historical

names = ['FULLintegrated','P0M','P0T','P1M','P1T','frozen4','sLLFgrid',
         'A_pht_pairedABC_4','A_pht_direct_4','A_wall_pairedABC_4','A_pht_pairedABC_1',
         'costmix','old4h']
def init(regime):
    it.init(regime)
    historical.ker.init()

def block(bounds):
    lo, hi = bounds
    v = np.empty((hi-lo,8,2,len(names),8),'f4')
    for p in range(lo,hi):
        legacy = historical.task(p)
        v[p-lo,:,:, -2,:] = legacy[:,:,5,6:14]
        v[p-lo,:,:, -1,:] = legacy[:,:,0,6:14]
        for j in range(8):
            for k in range(2):
                grouped.reset()
                day = fleet.days[p,j,k]
                seed = (p*8+j)*2+k+reg*530739
                for idx,(mode,net,h,cad,rule,budget,par,th,cw) in enumerate(policies):
                    coef = co[par][p,j]
                    result, _ = native.run(day,coef,fleet.starts[p,j,k],mode,0,net,h,cad,cw,seed,rule,budget,th,0)
                    assert result[4] == 0
                    assert abs(result[0]-result[6:].mean())<1.e-7
                    v[p-lo,j,k,idx,:] = result[6:]
    # Panel parity for every selected arm guards against source versions, seeds and column swaps.
    avg = v.mean(axis=(1,2,4),dtype='d')
    err = abs(avg - target[lo:hi])
    if err.max() > 1.e-5:
        idx=np.unravel_index(err.argmax(),err.shape)
        raise ValueError((reg,lo+idx[0],names[idx[1]],err.max(),avg[idx],target[lo+idx[0],idx[1]]))
    path = out/f'r{reg}_p{lo:05}.npz'
    np.savez_compressed(path, v=v, error=err.max(axis=0))
    return lo,hi

if __name__=='__main__':
    meta={}
    for reg in (0,1):
        fleet.configure_data(3,reg,'legacy')
        n=len(fleet.days)
        historical.days=fleet.days
        models=historical.br.load_models()
        chunks=[]
        for start in range(0,n,64):
            x=fleet.X[start:start+64]; theta=historical.parameters(x,reg)
            value,_=historical.br.routes(('confirmation','stress')[reg],x,theta,models)
            chunks.append(value[:,:,:,[historical.br.MODES.index(k) for k in ('v2','menu','matched','uniform')]])
        historical.theta=np.concatenate(chunks)
        co={'integrated':it.coeff(reg)['par'],'mix':fleet.params['mix'],'uncorr':fleet.params['uncorr']}
        policies=[]
        for a in names[:-2]:
            if a=='FULLintegrated':
                policies.append((7,1,72,1,31,4,'integrated',0.,1.))
            else:
                policies.append(fleet.policy_info(a))
        target=np.stack([np.load(root/'results/panel'/f'3_{reg}_legacy_{a}.npz')['panels'][:,0] for a in names],axis=-1)
        bounds=[(l,min(l+16,n)) for l in range(0,n,16)]
        todo=[(l,h) for l,h in bounds if not (out/f'r{reg}_p{l:05}.npz').exists()]
        started=time.time()
        with mp.get_context('fork').Pool(opt.workers,initializer=init,initargs=(reg,)) as pool:
            for i,_ in enumerate(pool.imap_unordered(block,todo),1):
                if i%32==0 or i==len(todo):print(reg,i,len(todo),round(time.time()-started),flush=True)
        mx=np.max([np.load(out/f'r{reg}_p{l:05}.npz')['error'] for l,_ in bounds],axis=0)
        meta[str(reg)]={'panels':n,'max_panel_abs_error':dict(zip(names,map(float,mx)))}
    (out/'vehicle_manifest.json').write_text(json.dumps({'models':names,'audit':meta},indent=2))
