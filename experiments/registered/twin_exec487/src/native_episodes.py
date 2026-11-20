"""Direct-source ACN/SustainGym policy execution on deterministic locked fleet episodes."""
import numpy as np,sys,ast,json,types,os,datetime,multiprocessing as mp,warnings,ctypes
from pathlib import Path
from time import perf_counter
import cvxpy as cp
from gymnasium import spaces
import pandas as pd
from upstream import Env,Base,Fixture,single_phase_single_constraint,session_generator,AdaptiveSchedulingAlgorithm,ObjectiveComponent,quick_charge,equal_share,total_energy,tou_energy_cost,demand_charge
R=Path(__file__).resolve().parents[1];D=R/'data';O=R/'results'
class API(Fixture):
 def get_prices(self,n,start=None):
    return np.array([price(t) for t in range(self.current_time,self.current_time+n)])
 def get_demand_charge(self):return 15.51
 def get_prev_peak(self):return self.data['peak']/.208
def price(t):
 h=t%288//12;return .36 if 16<=h<21 else .09 if 10<=h<15 else .18
def model(q):
    ns=dict(cp=cp,np=np,spaces=spaces,Any=object,EVChargingEnv=Env,BaseAlgorithm=Base,acns=types.SimpleNamespace(ChargingNetwork=object),solve_mosek=lambda pr:pr.solve(solver='CLARABEL'),MAX_ACTION=1)
    def selected(file,names):
        text=(R/'vendor/sustain'/file).read_text();return '\n'.join(ast.get_source_segment(text,v) for v in ast.parse(text).body if getattr(v,'name','') in names)
    exec('from __future__ import annotations\n'+selected('env.py',['magnitude_constraint'])+'\n'+selected('baselines.py',['MPC']),ns)
    return ns['MPC'](q,12)
def task(x):
 reg,j,k,arm=x;a=DATA[reg][0,j,k];phase=a[:,10].astype(int);net=np.r_[np.ones((1,8)),np.stack([phase==i for i in range(3)])];lim=np.r_[64,32,32,32]
 infra=single_phase_single_constraint(8,64,allowable_pilots=[np.array([0,32])]*8,is_continuous=np.ones(8,bool))
 infra.update(constraint_matrix=net,constraint_limits=lim,phases=np.zeros(8),constraint_ids=['feeder','A','B','C'])
 def dc(r,infrastructure,interface,**kw):return demand_charge(r,infrastructure,interface,**kw)/(30-min(interface.current_time//288,29))
 if arm=='ASAQC':alg=AdaptiveSchedulingAlgorithm([ObjectiveComponent(quick_charge),ObjectiveComponent(equal_share,1e-12)],solver='CLARABEL',max_recompute=1)
 if arm=='ASAPM':alg=AdaptiveSchedulingAlgorithm([ObjectiveComponent(total_energy,.3),ObjectiveComponent(tou_energy_cost),ObjectiveComponent(dc),ObjectiveComponent(quick_charge,1e-6),ObjectiveComponent(equal_share,1e-12)],solver='CLARABEL',max_recompute=1)
 if arm=='sustainMPC':
    obj=Env();obj.num_stations=8;obj.moer_forecast_steps=36;obj.action_space=spaces.Box(0,1,(8,),np.float32)
    obj.cn=types.SimpleNamespace(_phase_angles=np.zeros(8),constraint_matrix=net,magnitudes=lim,station_ids=[str(i) for i in range(8)])
    alg=model(obj)
 energy=np.zeros(8);past=np.zeros((8,4));bill=0;peak=0.;viol=0;calls=0;fail=0;clipped=0;t0=perf_counter()
 for t in range(int(a[:,0].min()),int(a[:,1].max())):
    active=(a[:,0]<=t)&(a[:,1]>t);idx=np.flatnonzero(active&(a[:,4]-energy>.025));cmd=np.zeros(8)
    if len(idx):
      wanted=np.maximum(0,a[:,4]-energy);hor=np.maximum(1,np.minimum(72,np.rint(a[:,2])-(t-a[:,0]))).astype(int)
      try:
        if arm=='sustainMPC':
            mo=EM[(j*288+t)%len(EM)];pref=32*alg.get_action(dict(demands=np.where(active,wanted,0.),forecasted_moer=mo,est_departures=hor))
        else:
            ss=session_generator(len(idx),a[idx,0].astype(int).tolist(),(t+hor[idx]).tolist(),a[idx,4].tolist(),wanted[idx].tolist(),a[idx,5].tolist(),station_ids=[str(i) for i in idx])
            api=API(dict(period=5,current_time=t,infrastructure_info=infra,active_sessions=ss,peak=peak));alg.register_interface(api)
            vals=alg.run();pref=np.array([vals.get(str(i),[0.])[0] for i in range(8)])
        calls+=1
      except (cp.error.SolverError,ValueError,TypeError) as ex:
        if fail==0:print('fallback',reg,j,k,arm,type(ex).__name__,str(ex)[:190],flush=True)
        fail+=1;pref=np.zeros(8)
      bound=np.where(active,np.minimum(a[:,5],wanted/(.208/12)),0)
      # Exact Euclidean projection on the one-feeder laminar 8-A integer grid by marginal gain.
      floor=np.minimum(4,np.floor(bound/8+1e-8)).astype(int);usage=np.zeros(3);steps=0
      while steps<8:
        diff=2*(np.clip(pref,0,32)-cmd)/8-1;diff[(cmd/8>=floor)|(usage[phase]>=4)]=-np.inf;k0=diff.argmax()
        if diff[k0]<=0:break
        cmd[k0]+=8;usage[phase[k0]]+=1;steps+=1
      clipped+=int(np.max(abs(cmd-pref))>1e-4)
    viol+=int(cmd.sum()>64.00001 or np.max(np.bincount(phase,weights=cmd,minlength=3))>32.00001)
    past=np.roll(past,1,axis=1);past[:,0]=cmd
    soc=a[:,9]+(1-a[:,9])*energy/a[:,3];curve=np.where(soc<=a[:,7],1.,np.maximum(.10,(np.maximum(0,1-soc)/(1-a[:,7]))**1.35))
    allowed=np.array([min(row[:int(l)+1]) for row,l in zip(past,a[:,8])])
    if reg:
        curve=np.where(soc<=a[:,7],1.,np.maximum(.08,(1-soc)/(1-a[:,7])))
        allowed=np.where(a[:,8]>0,np.minimum(cmd,.55*allowed+.45*(past[:,1:4]@np.array([.45,.30,.25]))),allowed)
    e=np.minimum(np.maximum(0,a[:,3]-energy),np.minimum(allowed,a[:,6]*curve)*.208/12);energy+=e;bill+=e.sum()*price(t);peak=max(peak,e.sum()*12)
 unmet=np.maximum(0,a[:,3]-energy);return dict(id=f'B.{("normal","stress")[reg]}.{arm}',panel=0,case=j,future_day=k,n=8,unmet=float(unmet.mean()),cost=bill/8,service=float(np.mean(unmet<=.5)),violations=viol,solves=calls,fallback=fail,projected_ticks=clipped,seconds=perf_counter()-t0)
def main():
 global DATA,EM
 DATA=[np.load(D/f'cohort_3_{g}.npz')['day'][:1] for g in [0,1]]
 f=next(iter(sorted(D.glob('moer_*SCE*'))),next(iter(sorted(D.glob('moer_*')))))
 z=pd.read_csv(f);EM=z[[f'f{i}' for i in range(1,13)]].to_numpy()
 work=[(g,j,k,a) for j in range(8) for k in (0,1) for g in (0,1) for a in ('ASAQC','ASAPM','sustainMPC')]
 folder=O/'native_days';folder.mkdir(exist_ok=True);records=[]
 with mp.get_context('fork').Pool(int(os.environ.get('WORKERS',4))) as pool:
    for v in pool.imap_unordered(task,work,chunksize=1):
        (folder/(v['id']+'_'+str(v['case'])+'_'+str(v['future_day'])+'.json')).write_text(json.dumps(v));records.append(v)
        if len(records)%12==0:print(len(records),sum(v['fallback'] for v in records),flush=True)
 pd.DataFrame(records).to_csv(O/'native_episodes.csv',index=False)
if __name__=='__main__':
 warnings.filterwarnings('ignore',category=UserWarning);main()
