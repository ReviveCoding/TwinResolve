"""Independent support histories and repeated future fleets under the same four-hour dispatch solver."""
from pathlib import Path
import argparse, ctypes, hashlib, multiprocessing as mp, os, time
import numpy as np
import pandas as pd
from build_dispatch import build
import original_experiment as exp

SRC=Path(__file__).resolve().parent
ROOT=SRC.parent
NS=48156613
SPLITS={'train':0,'development':1,'calibration':2,'confirmation':3,'stress':4}
REF=[(1,2),(2,3),(3,1)]
ID=[(h,p) for h in range(4) for p in range(4) if (h,p) not in REF]
ACTIONS=[(0.,0.),(1.,0.),(0.,1.),(1.,1.),(.5,.5),(.5,0.),(0.,.5)]
VIEWS=['none','behavior','physics']
def load_calibration(cal_file):
    assert hashlib.sha256(Path(cal_file).read_bytes()).hexdigest()=='9e2bf20576e4bf520a5a66173349b9b7ad2f713426394682c6c94efac64ed7f6'
    exp.cal=pd.read_csv(cal_file).to_numpy(float)
    group=np.clip((exp.cal[:,0]//3).astype(int),0,7)
    exp.maps=np.array([np.median(exp.cal[group==i if (group==i).sum()>=8 else np.ones(len(group),bool)][:,[2,3]],axis=0) for i in range(8)])

def init(cal_file):
    global native
    load_calibration(cal_file)
    native=ctypes.CDLL(str(SRC/'dispatch.so'))
    ptr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    native.replay_extended.argtypes=[ptr,ctypes.c_int,ptr,ctypes.c_int,ptr]
    native.replay_extended.restype=None

def fleet(rng,h,p,sh,sp,regime,stress):
    d=exp.day(rng,h,p,sh,sp)
    # v1 coupled later arrival and shorter stay. Independent variants preserve arrival or restore duration.
    if h==2:
        shift=[0,30,60,90][sh]//5
        if regime==0:d[:,1]+=np.rint(.65*shift)
        elif regime==1:d[:,:2]-=shift
    if stress:
        factor=np.exp(rng.normal(0,.14))
        d[:,3]=np.clip(d[:,3]*factor,2,72)
        d[:,0:2]+=int(rng.integers(-4,5))
    return d

def signals(rng,hist,stress):
    a=np.concatenate(hist)
    ix=rng.permutation(len(a));n=6
    stay=np.log((a[:,1]-a[:,0])/a[:,2]); req=np.log(a[:,3]/a[:,4])
    rows=a[ix]; m=len(rows); T=10
    command=np.zeros((m,T))
    for k in range(T):
        prior=command[:,k-1] if k else np.zeros(m)
        command[:,k]=np.where(rng.random(m)<(.25 if k<4 else .48),rng.choice([0.,8.,16.,24.,32.],m),prior)
    # Archived support pulses differ by view only in whether the trace is read.
    # They precede all decision days. Their metered energy is recorded separately.
    command[6:30,:]=np.array([8,8,8,8,24,24,24,24,8,8])
    soc=rng.uniform(.35,.95,(m,1))
    curve=np.minimum(1,np.maximum(.1,((1-soc)/(1-rows[:,7,None]))**1.35))
    cap=rows[:,6,None]*curve
    cand=np.stack([np.minimum.reduce([np.roll(command,l,axis=1) for l in range(k+1)]) for k in range(4)],axis=2)
    actual=np.minimum(np.take_along_axis(cand,rows[:,8].astype(int)[:,None,None].repeat(T,1),axis=2)[:,:,0],cap)
    noise=rng.normal(0,.38,actual.shape)
    obs=np.maximum(0,actual+noise)
    valid=np.ones(m,dtype=bool)
    if stress:valid=rng.random(m)>.65
    out=[];params=[]
    for view in range(3):
        bidx=ix[:32] if view==1 else ix[:n]
        subset=np.arange(30) if view==2 else np.arange(n)
        subset=subset[valid[subset]]
        if len(subset):
            sig=obs[subset,3:];pil=command[subset,3:];c=cand[subset,3:,:]
            high=sig.max(1)
            expected=np.minimum(c,high[:,None,None])
            error=np.minimum(abs(sig[:,:,None]-expected),8).mean((0,1))
            weights=np.exp(-2*(error-error.min()));weights/=weights.sum()
            lag=float(weights@np.arange(4))
            active=pil>0
            efficiency=np.mean(np.log(np.clip((sig[active]+.8)/(pil[active]+.8),.15,1.12)))-np.log(.9) if active.any() else 0.
            nz=(pil>0)&(abs(pil-np.roll(pil,1,axis=1))<1)
            plate=np.median(np.clip((sig[nz]+1)/(pil[nz]+1),.25,1.08)) if nz.any() else .9
        else:
            lag=.5;efficiency=0.;plate=.9;error=np.zeros(4)
        bound=np.quantile(stay[bidx],[.2,.5,.8]);rbound=np.quantile(req[bidx],[.2,.5,.8])
        # New deadline and demand repair uses asymmetric directions and observed spread;
        # old heads reproduce the v1 shrinkage on this support.
        old=np.array([stay[bidx].mean(),req[bidx].mean(),efficiency,0])
        new=np.array([.55*bound[1]+.45*bound[0],.55*rbound[1]+.45*rbound[2],np.log(np.clip(plate/.9,.33,1.12)),lag])
        x=np.r_[old[:3],stay[bidx].std(),req[bidx].std(),bound,rbound,error,lag,plate,len(subset)/30,
                hist[0][:,2].mean()/60,a[:,0].mean()/288,a[:,4].mean()/35]
        out.append(x)
        byhead=[]
        for template in [old,new]:
            arms=[]
            for ha,pa in ACTIONS:
                hw=.7346364154035145 if ha==1 else .5170001133166202 if ha else 0.
                pw=.7346364154035145 if pa==1 else .5170001133166202 if pa else 0.
                theta=np.clip(template*np.array([hw,hw,pw,pw]),[-.7,-.6,-1,0],[.6,.6,.11,3])
                arms.append(np.r_[theta,stress])
            byhead.append(arms)
        params.append(byhead)
    # Additional control. All archived pulses are physically identical between read and blinded arms.
    active_energy=float(np.mean(actual[6:30,3:]*208/12000,axis=0).sum())
    # The same histories at a constant 8 A, without a pulse. The leading three bins are warm-up.
    constant_energy=float(np.mean(np.minimum(8,cap[6:30]))*7*208/12000)
    kwh=np.array([active_energy,constant_energy])
    return np.asarray(out),np.asarray(params),kwh

def replay(rows,params):
    pars=np.ascontiguousarray(params,float);o=np.empty((len(pars),6))
    native.replay_extended(np.ascontiguousarray(rows,float),len(rows),pars,len(pars),o)
    return o

def generate(task):
    split,g=task
    z=SPLITS[split];arr=[];f=8 if split=='train' else 16
    for j in range(8):
        rng=np.random.default_rng(np.random.SeedSequence([NS,z,g,j,0]))
        options=REF if split in ('confirmation','stress') else ID
        h,p=options[(8*g+j)%len(options)]
        sh,sp=rng.integers(1,4,2);regime=(g+j)%3;stress=split=='stress'
        hist=[fleet(rng,h,p,sh,sp,regime,stress) for _ in range(7)]
        x,params,probe=signals(rng,hist,stress)
        uniq,inv=np.unique(params.reshape(-1,5).round(10),axis=0,return_inverse=True)
        total=0;first=None
        for k in range(f):
            future=np.random.default_rng(np.random.SeedSequence([NS,z,g,j,1,k]))
            outcomes=replay(fleet(future,h,p,sh,sp,regime,stress),uniq)[inv].reshape(3,2,len(ACTIONS),6)
            if not k:first=outcomes
            total=total+outcomes
        arr.append((x,total/f,first,np.array([h,p,sh,sp,regime]),probe))
    order=np.random.default_rng([NS,z,g,99]).permutation(8)
    return g,[np.stack([arr[i][k] for i in order]) for k in range(5)]

def run(split,count,calfile,workers,output):
    t=time.perf_counter()
    with mp.get_context('fork').Pool(workers,initializer=init,initargs=(calfile,)) as pool:
        res=sorted(pool.imap_unordered(generate,[(split,i) for i in range(count)]))
    d={s:np.stack([item[1][k] for item in res]) for k,s in enumerate(['x','y','first','meta','probe'])}
    assert np.max(d['y'][...,4])==0 and np.allclose(d['y'][:,:,0,0,0],d['y'][:,:,2,1,0])
    np.savez_compressed(output/(split+'.npz'),**d)
    print(split,count, 'elapsed',round(time.perf_counter()-t,2),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--stages',nargs='+',required=True);parser.add_argument('--test-size',type=int,default=128);parser.add_argument('--workers',type=int,default=6);parser.add_argument('--calibration',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    build()
    counts={'train':256,'development':64,'calibration':64,'confirmation':args.test_size,'stress':32}
    for stage in args.stages:run(stage,counts[stage],args.calibration,args.workers,args.out)
