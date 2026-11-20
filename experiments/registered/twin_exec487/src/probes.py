"""Fresh pulse and decision-query trials. Preserve archived observation and posterior rules."""
from pathlib import Path
import sys,inspect,itertools,json
import numpy as np
from scipy.special import softmax
import pandas as pd
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'archive/src'))
import pulse,acquire
RES=R/'results'
def response(p,lag,cap,law):
    if law!='carryover':return pulse.response(p,lag,cap,law=='smooth')
    exposure=0.;values=[]
    for cmd in p:
        if cmd>8:
            available=8+(cmd-8)*np.clip(exposure-lag+1,0,1)
            exposure=min(4,exposure+1)
        else:
            available=cmd;exposure*=.5
        values.append(min(cap,available))
    return np.array(values)
def pulse_cases(n,seed,law,save=None):
    rng=np.random.default_rng(seed);world=list(itertools.product(range(4),range(4,25,2)));lg,cp=np.array(world).T
    ids=rng.integers(len(world),size=n);lost=rng.uniform(0,6,n)*3
    us=[(r,k) for r in (2,3) for k in (0,1)]
    lens=[len(pulse.trace(r,'long',k)) for r,k in us];noise=rng.normal(0,.75,(n,sum(lens)));cuts=np.r_[0,np.cumsum(lens)[:-1]]
    def marginal(l,c,m):return response([16]*3,l,c,m).sum()-3*min(8,c)
    true=np.array([marginal(l,c,law) for l,c in world])[ids]-lost
    expectation=np.array([marginal(l,c,'hard') for l,c in world])
    out=[]
    for design in ('long','repeat','adjacent'):
        ts=[pulse.trace(r,'contrast' if design=='adjacent' else design,k) for r,k in us]
        assert all(np.sum(t==16)==2*r for t,(r,k) in zip(ts,us))
        def templates(law):return np.stack([np.concatenate([response(t,l,c,law) for t in ts]) for l,c in world])
        raw=templates('hard');obs=templates(law)[ids]+noise
        for channel in ('total','wave'):
            X,Y=(raw,obs) if channel=='wave' else (np.add.reduceat(raw,cuts,1)/np.sqrt(lens),np.add.reduceat(obs,cuts,1)/np.sqrt(lens))
            probs=softmax((2*Y@X.T-(X**2).sum(1))/(2*.75**2),axis=1)
            lag=np.stack([probs[:,lg==l].sum(1) for l in range(4)],1).argmax(1)
            take=probs@expectation>lost;regret=np.maximum(true,0)-take*true
            ok=cp[ids]>8
            if save is not None:save[f'P.{law}.{channel}_{design}']=regret.astype('f4')
            out.append(dict(id=f'P.{law}.{channel}_{design}',n=n,informative=int(ok.sum()),lag_accuracy=(lag[ok]==lg[ids][ok]).mean(),sign_error=(take!=(true>0)).mean(),regret=regret.mean(),regret_se=regret.std(ddof=1)/np.sqrt(n)))
    return out
def query_function():
    src=inspect.getsource(acquire.eval_cases)
    src=src.replace('lock=None):','lock=None,late=False):')
    src=src.replace("picks={k:decision", """draw=np.random.default_rng([seed,173]);car=draw.integers(0,2,N)
 options['random']=draw.integers(0,2*nq,N)
 adaptive_arm=np.stack([choose(va,list(range(k*nq,(k+1)*nq))) for k in (0,1)])
 options['fixedVehicle']=adaptive_arm[car,rows]
 picks={k:decision""")
    src=src.replace("reg={k:","""valid=draw.random(N)>=.5 if late else np.ones(N,dtype=bool)
 picks={k:np.where(valid,v,picks['none']) for k,v in picks.items()}
 reg={k:""")
    src=src[:src.index(" ref=reg['adaptive']")]+"""\n return lock,actual,reg,picks,valid\n"""
    ns=dict(vars(acquire));exec(src,ns);return ns['eval_cases']
if __name__=='__main__':
    ns=210611207;records=[];qrows=[];raw={};pulse_raw={}
    for i,law in enumerate(('hard','smooth','carryover')):
        pulse_cases(4096,[ns,i,1],law)
        records+=pulse_cases(8192,[ns,i,2],law,pulse_raw)
    fn=query_function();hard=acquire.Plant(False);smooth=acquire.Plant(True)
    lock=fn(6000,ns+7,hard,hard)[0]
    keys={'none':'none','random':'random','entropy':'entropy','fixedType':'best_fixed','fixedVehicle':'fixedVehicle','joint':'adaptive','noContrast':'no_contrast'}
    for i,env in enumerate(('hard','smooth','lateMissing')):
        _,m,r,d,valid=fn(8192,ns+20+i,smooth if env=='smooth' else hard,hard,lock,env=='lateMissing')
        for key,l in keys.items():
            ident=f'V.{env}.{key}';raw[ident]=r[l].astype('f4');diff=r['best_fixed']-r[l]
            qrows.append(dict(id=ident,n=len(diff),regret=m[l]['regret'],wrong=m[l]['wrong'],changed=(d[l]!=d['none']).mean(),timely=0 if key=='none' else valid.mean(),gain_fixed=diff.mean(),paired_se=diff.std(ddof=1)/np.sqrt(len(diff)),fixed_type=lock))
    np.savez_compressed(RES/'pulse_case_regret.npz',**pulse_raw)
    pd.DataFrame(records).to_csv(RES/'pulse.csv',index=False);pd.DataFrame(qrows).to_csv(RES/'query.csv',index=False);np.savez_compressed(RES/'query_case_regret.npz',**raw)
    print('18 pulse, 21 query cells',lock,pulse.theorem(),flush=True)
