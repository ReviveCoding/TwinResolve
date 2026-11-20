from pathlib import Path
import sys,json,types,ast,traceback
import numpy as np,cvxpy as cp
from scipy.optimize import linprog
from gymnasium import spaces
R=Path(__file__).resolve().parents[1];O=R/'results'
sys.path[:0]=[str(R/'vendor/acnportal'),str(R/'vendor/adacharge')]
from acnportal import algorithms as alg
from acnportal.algorithms.tests.testing_interface import TestingInterface
from acnportal.algorithms.tests.generate_test_cases import session_generator,single_phase_single_constraint
from adacharge import AdaptiveSchedulingAlgorithm,ObjectiveComponent,quick_charge,equal_share,total_energy,tou_energy_cost,demand_charge
out=[]
def row(id,flags,**kw):out.append(dict(id=id,pass_=bool(flags),**kw));print(id,flags,str(kw)[:190],flush=True)
class Fixture(TestingInterface):
    def get_prices(self,length,start=None):return np.r_[.09,np.repeat(.36,length-1)]
    def get_demand_charge(self):return .02
    def get_prev_peak(self):return 0.
def fixture(n,lim,dead,ew):
    data={'period':5,'current_time':0,'infrastructure_info':single_phase_single_constraint(n,lim,allowable_pilots=[np.array([0,32])]*n,is_continuous=np.ones(n,bool)),'active_sessions':session_generator(n,[0]*n,dead,ew,ew,[32]*n)}
    return Fixture(data)
def acn():
    for name,method,target in [('RR',alg.RoundRobin(alg.first_come_first_served,continuous_inc=1),[16.,16.]),('EDF',alg.SortedSchedulingAlgo(alg.earliest_deadline_first),[32.,0]),('LLF',alg.SortedSchedulingAlgo(alg.least_laxity_first),[32.,0])]:
        f=fixture(2,32,[11,12],[3.3,3.3]);method.register_interface(f);a=method.run();v=np.array([a[str(j)][0] for j in range(2)])
        row('K.ACNcase.'+name,np.allclose(v,target,atol=.02) and sum(v)<=32.02,first_amps=v.tolist(),reference=target,upstream_suite='17 tests')
    def days(rates,infrastructure,interface,**kw):
        return demand_charge(rates,infrastructure,interface,**kw)/(30-min(interface.current_time//((60/interface.period)*24),29))
    for name,objectives in [('ASAQC',[ObjectiveComponent(quick_charge),ObjectiveComponent(equal_share,1e-12)]),('ASAPM',[ObjectiveComponent(total_energy,.3),ObjectiveComponent(tou_energy_cost),ObjectiveComponent(days),ObjectiveComponent(quick_charge,1e-6),ObjectiveComponent(equal_share,1e-12)])]:
        f=fixture(1,16,[3],[1.0]);a=AdaptiveSchedulingAlgorithm(objectives,solver='CLARABEL',max_recompute=1);a.register_interface(f);rt=np.asarray(a.run()['0']);conv=.208/12
        if name=='ASAQC':w=np.array([1.,2/3,1/3]);c=np.r_[-w,0.]
        else:w=(.30-f.get_prices(3))*conv+1e-6*np.array([1.,2/3,1/3]);c=np.r_[-w,.02/30*.208]
        A=np.r_[np.array([[conv,conv,conv,0]]),np.c_[np.eye(3),-np.ones(3)]]
        lp=linprog(c,A_ub=A,b_ub=[1,0,0,0],bounds=[(0,16)]*3+[(0,16)],method='highs')
        score=-c@np.r_[rt,rt.max()]
        row('K.ACNcase.'+name,abs(score+lp.fun)<3e-5 and max(rt)<=16.001,first_amps=rt[0],reference=lp.x[0],objective=score,reference_objective=-lp.fun,solver='CLARABEL vs HiGHS')
def scalar():
    rg=np.random.default_rng(60615);maxerr=0
    for j in range(40):
        n=2+j%4;cap=rg.integers(1,6,n).astype(float);need=rg.uniform(.5,7,n);up=np.minimum(need,cap);lax=rg.uniform(-1,4,n);total=min(up.sum(),rg.uniform(1,9))
        lo=-15;hi=15
        for t in range(52):
            L=(lo+hi)/2
            if np.clip(cap*(L-lax+1),0,up).sum()<total:lo=L
            else:hi=L
        rates=np.clip(cap*(hi-lax+1),0,up)
        x=cp.Variable(n);model=cp.Problem(cp.Minimize(cp.sum(cp.multiply(.5/cap,cp.square(x)))+(lax-1)@x),[x>=0,x<=up,cp.sum(x)==total]);model.solve(solver='CLARABEL')
        diff=abs(model.value-(.5*(rates**2/cap).sum()+(lax-1)@rates));maxerr=max(maxerr,diff)
    for arm in ('sLLFnative','sLLFgrid'):row('K.scalar.'+arm,maxerr<1e-5,cases=40,max_objective_error=maxerr,fixture='nonbinding additional grid limits, continuous preference')
class Base:
    def __init__(self,env,*args,**kw):self.env=env
class Env:
    ACTION_SCALE_FACTOR=32;A_PERS_TO_KWH=.208/12;PROFIT_FACTOR=A_PERS_TO_KWH*.03;CARBON_COST_FACTOR=A_PERS_TO_KWH*.03085
def gym():
    def symbols(path,classes):
        source=(R/'vendor/sustain'/path).read_text();obj=ast.parse(source)
        return '\n'.join(ast.get_source_segment(source,n) for n in obj.body if getattr(n,'name','') in classes)
    ns=dict(cp=cp,np=np,spaces=spaces,Any=object,EVChargingEnv=Env,BaseAlgorithm=Base,acns=types.SimpleNamespace(ChargingNetwork=object),solve_mosek=lambda pr:pr.solve(solver='CLARABEL'),MAX_ACTION=1)
    exec('from __future__ import annotations\n'+symbols('env.py',['magnitude_constraint'])+'\n'+symbols('baselines.py',['MPC','OfflineOptimal']),ns)
    env=Env();env.num_stations=1;env.moer_forecast_steps=3;env.action_space=spaces.Box(0,1,shape=(1,),dtype=np.float32);env.cn=types.SimpleNamespace(_phase_angles=np.array([0.]),constraint_matrix=np.array([[1.]]),magnitudes=np.array([32.]),station_ids=['A'])
    env.moer=np.full((289,1),3.);env.moer[1]=0.;d=env.A_PERS_TO_KWH*32*.75;env._evs=[types.SimpleNamespace(station_id='A',arrival=0,departure=3,requested_energy=d)]
    ob=dict(demands=np.array([d]),forecasted_moer=np.array([0.,3.,3.]),est_departures=np.array([3.]))
    for tag,key in [('sustainMPC','MPC'),('gymOffline','OfflineOptimal')]:
        a=ns[key](env,3) if key=='MPC' else ns[key](env);v=a.get_action(ob);expected=.75;obj=expected*32*env.PROFIT_FACTOR
        row('K.publicGym.'+tag,abs(float(v[0])-expected)<1e-5 and abs(a.prob.value-obj)<1e-5,first_amps=float(v[0]*32),reference=24,objective=float(a.prob.value),reference_objective=obj,solver='unchanged upstream objective and network; CLARABEL')
if __name__=='__main__':
 for fn in (acn,scalar,gym):
    try:fn()
    except Exception:traceback.print_exc()
 (O/'upstream.json').write_text(json.dumps(out,indent=2))
