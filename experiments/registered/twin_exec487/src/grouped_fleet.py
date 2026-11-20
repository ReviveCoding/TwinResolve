"""Run outstanding methods day by day, sharing exact deterministic flow solves across methods."""
from pathlib import Path
import sys,os,time,json,multiprocessing as mp,hashlib,ctypes as ct
import numpy as np
import fleet_batch as f, native as nt
def initialize(r):
    global reset;nt.lib();nt.tables(r);reset=ct.CDLL(str(nt.R/'src/dispatch.so')).clear_cache;reset.argtypes=[];reset.restype=None
def block(i):
    r=np.zeros((len(arms),i[1]-i[0],10),dtype='f8')
    for p in range(*i):
      harm=np.empty((len(arms),16,8),'f4');positions=0
      for j in range(8):
        for k in range(2):
          reset();day=f.days[p,j,k];chosen=f.starts[p,j,k];seed=((p*8+j)*2+k+f.REG*530739);cache={}
          for ai,(mode,neural,h,cad,rule,check,par,th,mu) in enumerate(conf):
            coef=(f.qcache[par[6:]] if par.startswith('query_') else f.params[par])[p,j]
            key=(mode,neural,h,cad,rule,check,coef.tobytes(),th,mu)
            if key not in cache:cache[key]=nt.run(day,coef,chosen,mode,sc,neural,h,cad,mu,seed,rule,check,th,law)
            val,log=cache[key];assert val[4]==0 and abs(val[0]-val[6:].mean())<1e-8
            r[ai,p-i[0],:6]+=val[:6]/16;r[ai,p-i[0],8:]+=log[:2]/16
            harm[ai,positions]=val[6:]-H[p,j,k]
          positions+=1
      d=harm.reshape(len(arms),-1);sr=np.sort(d,axis=1);r[:,p-i[0],6]=(d>.1).mean(1);r[:,p-i[0],7]=(sr[:,-12:].sum(1)+.8*sr[:,-13])/12.8
    return i[0],r
def run(s,reg,env,names,workers):
    global arms,conf,sc,law,H
    pref=f'{s}_{reg}_{env}_';arms=[a for a in names if not (f.RESULT/(pref+a+'.npz')).exists()]
    if not arms:return
    f.configure_data(s,reg,env);n=len(f.days);sc=f.spec[env];law=sc if sc in (1,2,3) else 0
    for a in arms:
        par=f.policy_info(a)[6]
        if par.startswith('query_'):f.querypars(par[6:])
    if env=='lateQuery':f.querypars('joint_4')
    conf=[]
    for a in arms:
        z=list(f.policy_info(a))
        if env=='lateQuery' and z[6]=='mix':z[6]='query_joint_4'
        if a in ('A_directRate','A_directHarm'):z[7]=json.loads((f.D/f'thresholds_{reg}.json').read_text())[a]
        conf.append(tuple(z))
    H=np.load(f.CACHE/(pref+'H0735.npy'),mmap_mode='r')
    # Save durable slices independently so a restarted computation resumes from the same panel and model.
    key=hashlib.sha256(('|'.join(arms)+pref).encode()).hexdigest()[:16];folder=f.CACHE/('blocks_'+key);folder.mkdir(exist_ok=True)
    batch=32;todo=[(i,min(n,i+batch)) for i in range(0,n,batch) if not (folder/f'{i}.npy').exists()]
    ts=time.perf_counter()
    with mp.get_context('fork').Pool(workers,initializer=initialize,initargs=(reg,)) as pool:
        for i,y in pool.imap_unordered(block,todo,chunksize=1):np.save(folder/f'{i}.npy',y)
    mat=np.concatenate([np.load(folder/f'{i}.npy') for i in range(0,n,batch)],axis=1);assert mat.shape==(len(arms),n,10)
    for a,v in zip(arms,mat):np.savez_compressed(f.RESULT/(pref+a+'.npz'),panels=v,n=n,group_elapsed_sec=time.perf_counter()-ts)
    print(s,reg,env,len(arms),n,round(time.perf_counter()-ts,1),flush=True)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('plan');parser.add_argument('--workers',type=int,default=6);a=parser.parse_args()
    for s,r,e,q in json.loads(Path(a.plan).read_text()):run(s,r,e,q,a.workers)
