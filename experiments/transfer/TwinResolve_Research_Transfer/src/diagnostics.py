"""Counterfactual support tests, economic sensitivity, and independent integrity checks."""
import argparse,ctypes,hashlib,itertools,json,subprocess,tempfile,time
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import bank as sim
from common import ROOT,OUT,interval
from control import train,read,SEEDS,allocate
from planning import game_days,game_eval,TYPES

def probe(banks):
    tr=read('train',banks);b=read('confirmation',banks);x=b['x'];n=len(x)
    y=b['y'];ii=np.broadcast_to(np.arange(8),(n,8));gp=np.arange(n)[:,None]
    phys=np.zeros((n,8),int);phys[:,:4]=2;no=np.zeros_like(phys)
    eta=json.loads((OUT/'controller_lock.json').read_text())['lam']
    outcomes=[];changes=[]
    for seed in SEEDS:
        models,_=train(tr,seed);q=sim.np.stack([m.predict(x[:,:,j].reshape(-1,x.shape[-1])).reshape(n,8,4,2) for j,m in enumerate(models)],axis=2)
        def score(view):
            val=q[gp,ii,view];ac=np.stack([allocate(z,8) for z in val[...,0]+eta*val[...,1]])
            return y[gp,ii,view,1,ac].mean(1),ac
        observed,a=score(phys);blind,bb=score(no)
        outcomes.append(blind-observed);changes.append((a!=bb).mean())
    diff=np.mean(outcomes,axis=0)
    truth=np.where(b['meta'][:,:,1]==3,b['meta'][:,:,3],0)
    accuracy={}
    for j in [0,2]:
        guess=x[:,:,j,11:15].argmin(-1)
        for sub,mask in [('all',np.ones_like(truth,bool)),('true_delay',truth>0)]:
            accuracy[V[j]+sub]={'n':int(mask.sum()),'exact':float((guess[mask]==truth[mask]).mean()),'within_one':float((abs(guess[mask]-truth[mask])<=1).mean())}
    # Each view P reads 24 historical probe traces; both blind/read physically receive the same pulses.
    energy=b['probe'][:,:4];delta=energy[:,:,0]-energy[:,:,1]
    return dict(forced_queries_per_panel=4,eligible_histories_per_query=24,read_gain_kWh=interval(diff[:,0]),
                read_extra_future_cost=interval(-diff[:,1]),fraction_repairs_changed=float(np.mean(changes)),
                incremental_historical_energy_kWh_per_probed_vehicle=interval(delta.mean(1)),
                lag_identification=accuracy)
V={0:'base_',2:'traces_'}

def ambiguity(cal,banks):
    sim.init(cal); b=read('confirmation',banks);out=[]
    for p in range(64):
        params=np.array([[0,0,0,0,0],[-.32,.22,0,0,0],[0,0,-.20,2.,0],[-.18,.13,-.13,1.,0]])
        ys=np.empty((2,2,4));common=np.tile(b['x'][p,0,0],(2,1))
        assert np.array_equal(common[0],common[1])
        # Both latent causes see byte-identical histories. Other seven cases keep their fixed
        # joint action and one block. The focal has a one-block action menu, including a joint half update.
        others=b['y'][p,1:,0,1,4,0].sum()
        sev=1+p%3
        for group in [0,1]:
            for truth,(h,phys) in enumerate([(1,0),(0,3)]):
                costs=[]
                for j in range(16):
                    rng=np.random.default_rng([814787,p,group,j])
                    d=sim.fleet(rng,h,phys,sev,sev,0,False)
                    costs.append(sim.replay(d,params)[:,0])
                ys[group,truth]=np.mean(costs,axis=0)
        a,other=ys; common_rule=a.mean(0).argmin();informed=a.argmin(1)
        bound=other.mean(0).min()-other.min(1).mean()
        future=other[:,common_rule].mean()-other[np.arange(2),informed].mean()
        shift=((others+other[:,common_rule])/8-(others+other[np.arange(2),informed])/8).mean()
        np.testing.assert_allclose(shift,future/8,atol=1e-10)
        out.append([p,bound,future,future/8,informed[0]!=informed[1],common_rule,*informed])
    d=pd.DataFrame(out,columns=['panel','empirical_bound_focal','separate_day_gain_focal','gain_across_eight','different_choices_A','common_A','typeH_A','typeP_A'])
    d.to_csv(OUT/'D3_ambiguity.csv',index=False);assert d.empirical_bound_focal.min()>-1e-12
    return dict(bound=interval(d.empirical_bound_focal),independent_focal=interval(d.separate_day_gain_focal),
                independent_panel=interval(d.gain_across_eight),distinct_decisions=float(d.different_choices_A.mean()),panels=len(d))
def sensitivity():
    rows=[]
    for scale in [.5,1.,2.]:
        def get(n,seed):
            demand,cost,flow=game_days(n,seed);return game_eval((demand,cost*scale,flow))
        train_bank=get(500,784101);held=get(512,1784103)
        for value in [.5,1.25,4.]:
            def owner(mat):return value*mat[:,1]+mat[:,2]+mat[:,3]
            methods={'optional_uniform':[t for t in TYPES if t[0]==t[1]],'optional_targeted':TYPES,
                     'positive_uniform':[t for t in TYPES if t[0]==t[1] and sum(t)>0],
                     'positive_targeted':[t for t in TYPES if sum(t)>0]}
            choices={name:min(lst,key=lambda k:(owner(train_bank[k]).mean(),sum(k),k)) for name,lst in methods.items()}
            for name,k in choices.items():
                baseline=choices['optional_uniform' if name.startswith('optional') else 'positive_uniform']
                a=held[k];b=held[baseline]
                rows.append([scale,value,name,*k,*interval(owner(b)-owner(a)),*interval(b[:,1]-a[:,1]),a[:,2].mean(),a[:,4].mean(),a[:,5].mean()])
    pd.DataFrame(rows,columns=['inconvenience_scale','shortfall_value','rule','rate_A','rate_B','objective_gain','lo','hi','service_gain_kWh','service_lo','service_hi','payout','short_A','short_B']).to_csv(OUT/'D4_rebates.csv',index=False)
def checks(cal,banks):
    sim.init(cal);rng=np.random.default_rng(95471)
    sha={}
    for p in [ROOT/'protocol.json',ROOT/'diagnostic_addendum.json',ROOT/'outputs/controller_lock.json']:
        sha[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha['protocol.json']==(ROOT/'protocol.sha256').read_text().split()[0]
    assert sha['controller_lock.json']==(ROOT/'qa/confirmation_lock.txt').read_text().strip()
    source=ROOT/'src/original_dispatch.cpp';maxerr=0.
    with tempfile.TemporaryDirectory() as t:
        so=Path(t)/'old.so';subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(source),'-o',str(so)],check=True)
        old=ctypes.CDLL(str(so));ptr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS');old.replay.argtypes=[ptr,ctypes.c_int,ptr,ctypes.c_int,ptr];old.replay.restype=None
        for i in range(64):
            ev=np.ascontiguousarray(sim.fleet(rng,i%4,(i//4)%4,2,3,i%3,False))
            params=rng.uniform([-.4,-.3,-.5],[.25,.35,.1],(4,3))
            legacy=np.empty((4,6));old.replay(ev,len(ev),params,len(params),legacy)
            extended=sim.replay(ev,np.column_stack([params,np.zeros((4,2))]))
            maxerr=max(maxerr,float(abs(legacy-extended).max()))
    assert maxerr<1e-9
    ids=np.array(list(itertools.product(range(4),repeat=8)))
    units=np.array([0,1,1,2]);ids=ids[units[ids].sum(1)<=8];err=0.
    for _ in range(20):
        reward=rng.normal(size=(8,4));reward[:,0]=0.
        best=reward[np.arange(8),allocate(reward,8)].sum();ref=reward[np.arange(8)[None,:],ids].sum(1).max()
        err=max(err,float(abs(best-ref)))
    assert err<1e-10
    panels=pd.read_csv(OUT/'T8_panels.csv.gz');chosen=panels.query("split=='confirmation' and days=='mean'").pivot(index='panel',columns='method',values='unmet')
    delta=interval(chosen.matched_joint-chosen.selective)
    expected=pd.read_csv(OUT/'T8_contrasts.csv').query("split=='confirmation' and days=='mean' and method=='selective' and baseline=='matched_joint'").iloc[0]
    np.testing.assert_allclose(delta,expected[['gain','lo','hi']].to_numpy(float),atol=1e-12)
    coverage=pd.read_csv(OUT/'T3_T4_intervals.csv')
    assert np.max(abs(coverage.coverage+coverage.early_miss+coverage.late_miss-1))<1e-10
    timings={}
    # Independent fitter throughput check. No artificial padding and no claim of wall-time matched training.
    target=rng.normal(0,.3,(1024,3))
    for label,fn in [('iterative',lambda x:sim.exp.offsets(x,16,16)),('closed',lambda x:np.clip(.5170001133166202*x,[-.7,-.6,-1.],[.6,.6,.11]))]:
        durations=[]
        for _ in range(5):
            start=time.process_time();[fn(v) for v in target];durations.append(time.process_time()-start)
        timings[label]=float(np.median(durations))
    return dict(protocol_hashes=sha,original_reruns=256,largest_difference_old_engine=maxerr,knapsack_checks=20,knapsack_max_error=err,primary_independent=list(delta),legacy_cpu_seconds_per_1024=timings)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--banks',type=Path,required=True);p.add_argument('--calibration',required=True);args=p.parse_args()
    with threadpool_limits(limits=1):
        (OUT/'D2_probe.json').write_text(json.dumps(probe(args.banks),indent=2))
        (OUT/'D3_ambiguity.json').write_text(json.dumps(ambiguity(args.calibration,args.banks),indent=2))
        sensitivity()
        (OUT/'D5_validation.json').write_text(json.dumps(checks(args.calibration,args.banks),indent=2))
