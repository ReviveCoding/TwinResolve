"""Run the pinned ASA-QC implementation directly in all sixteen actuator and information stress regimes."""
from pathlib import Path
import os,sys,inspect,json,numpy as np,pandas as pd,multiprocessing as mp,warnings
import native_episodes as ne
R,D,O=ne.R,ne.D,ne.O
def compile_task():
 s=inspect.getsource(ne.task).replace('def task(x):','def task_stress(x):').replace("reg,j,k,arm=x;a=DATA[reg][0,j,k];","""env,reg,j,k=x;arm='ASAQC';sc=env.rstrip('NS');a=DATA[reg][0,j,k].copy()
 before=a.copy();sub=CHOICE[reg][j,k]
 if sc=='earlyDemand':a[sub,1]=np.maximum(a[sub,0]+1,a[sub,1]-6);a[sub,3]*=1.2
 if sc in ('phase','phaseMissing'):
    phase0=a[:,10].astype(int);a[sub,10]=np.bincount(phase0,minlength=3).argmax()
 feeder=48 if sc in ('capacity','priceCapacity') else 64
 phase=""").replace('phase=phase=a','phase=a')
 s=s.replace('lim=np.r_[64,32,32,32]','lim=np.r_[feeder,32,32,32]').replace('single_phase_single_constraint(8,64','single_phase_single_constraint(8,feeder')
 s=s.replace("energy=np.zeros(8);past","seen=np.zeros(8);lastm=np.zeros(8);lastend=np.zeros(8);rg=np.random.default_rng([591778,reg,j,k]);miss_t=rg.integers(0,20,8);energy=np.zeros(8);past")
 s=s.replace("(a[:,4]-energy>.025)","(a[:,4]-seen>.025)").replace("np.maximum(0,a[:,4]-energy)","np.maximum(0,a[:,4]-seen)").replace("a[idx,4].tolist(),wanted[idx]","a[idx,4].tolist(),wanted[idx]")
 s=s.replace('while steps<8:', 'while steps<feeder//8:').replace('cmd.sum()>64.00001','cmd.sum()>feeder+.00001')
 s=s.replace('e=np.minimum(np.maximum',"""cap=a[:,6]*curve
    if sc in ('live4','live14','wake4'):
        sec=14 if sc=='live14' else 4
        live=np.array([np.all(v[:int(l)+1]>0) for v,l in zip(past,a[:,8])])
        med=(a[:,8]>0)&(live|(sc=='wake4'))
        prior=np.minimum(cap,past[:,1]);ideal=np.minimum(cap,cmd);allowed=np.where(med,ideal-sec/300*np.maximum(0,ideal-prior),allowed)
    if sc=='smooth':
        ideal=np.minimum(cap,cmd);tau=np.where(ideal>=lastend,14.,4.);allowed=np.clip(ideal+(lastend-ideal)*tau/300*(1-np.exp(-300/tau)),0,cmd);lastend=ideal+(lastend-ideal)*np.exp(-300/tau)
    e=np.minimum(np.maximum""")
 s=s.replace('energy+=e;bill+=e.sum()*price(t);',"""energy+=e;sense=e.copy()
    if sc in ('missing','phaseMissing'):
        missing=rg.random(8)<.25;sense=np.where(missing,lastm,np.where(t-a[:,0]==miss_t,.8*e+.2*lastm,e))
    if sc=='noise':sense=np.maximum(0,e+rg.normal(0,1,8)*.208/12)
    sense=np.where(active,sense,0);seen+=sense;lastm=sense;bill+=e.sum()*price(t)*(2 if sc in ('price','priceCapacity') and price(t)==.36 else 1);""")
 s=s.replace("id=f'B.{(\"normal\",\"stress\")[reg]}.{arm}'","id=f'S.{env}.ASAQC'")
 ns=dict(vars(ne));ns.update(DATA=DATA,CHOICE=CHOICE);exec(s,ns);return ns['task_stress']
def work(x):return fun(x)
def main():
 global DATA,CHOICE,fun
 from hashlib import sha256
 ns=int.from_bytes(sha256(b'TwinResolve/protocol/2026-11-20/v1').digest()[:4],'little')
 DATA=[np.load(D/f'cohort_3_{r}.npz')['day'][:1] for r in (0,1)];CHOICE=[np.argsort(np.random.default_rng([ns,3,r,708]).random((8,2,8)),axis=-1)[...,:2] for r in (0,1)]
 fun=compile_task();rg=json.load(open(D/'registry.json'));envs=list(rg['stress_specifications']);folder=O/'native_stress_days';folder.mkdir(exist_ok=True);records=[]
 tasks=[(e,int(e.endswith('S')),j,k) for j in range(8) for k in (0,1) for e in envs if not (folder/f'{e}_{j}_{k}.json').exists()]
 with mp.get_context('fork').Pool(int(os.environ.get('WORKERS',3))) as pool:
    for v in pool.imap_unordered(work,tasks,chunksize=1):
        e=v['id'].split('.')[1];(folder/f"{e}_{v['case']}_{v['future_day']}.json").write_text(json.dumps(v))
        records.append(v)
        if len(records)%32==0:print(len(records),flush=True)
 d=pd.DataFrame([json.loads(p.read_text()) for p in sorted(folder.glob('*.json'))]);d.to_csv(O/'native_stress_episodes.csv',index=False)
if __name__=='__main__':
 warnings.filterwarnings('ignore');main()
