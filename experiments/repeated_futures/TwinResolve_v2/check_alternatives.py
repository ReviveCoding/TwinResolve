"""Post-hoc controls for the published simple rival, the best finite-day score and signed patches."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from diagnose import IDS,paired_ci,read_plans


def compute_competitors(exp,bank,days,plans,panel_log):
    rows=[];paired_rows=[]
    for seed in exp.SEEDS:
        policy=exp.build_policy(bank['train_x'],bank['train_y'],bank['train_l'],seed,bank['cal_x'],bank['cal_l'])
        gains,_,_,progress=exp.estimates(policy,bank['ood_x'])
        for g in range(64):
            v,a=plans[seed,g]
            rng=np.random.default_rng([263,seed,list(exp.SPLITS).index('ood'),g])
            rank=rng.permutation(8); types=rng.integers(1,3,8)
            rd=np.zeros(8,int);rd[rank[:4]]=types[rank[:4]]
            rdm=np.zeros(8,int);nq=np.count_nonzero(v);rdm[rank[:nq]]=types[rank[:nq]]
            plans_here={'learning_progress':(rd,exp.allocate(progress[g,IDS,rd],8)),
                    'random_observation':(rdm,exp.allocate(gains[g,IDS,rdm],8)),
                    'no_extra_observation':(np.zeros(8,int),exp.allocate(gains[g,:,0],8))}
            for name,(q,act) in plans_here.items():
                original=bank['ood_y'][g,IDS,q,act].mean(axis=0)
                expected=panel_log.loc[(seed,g,name)]
                np.testing.assert_allclose(original[:5],expected[['unmet_kwh','cost_usd','fulfillment','peak_kw','violations']].to_numpy(float),atol=1e-12)
                new=days['B'][g,IDS,q,act].mean(axis=0)
                ref=days['B'][g,IDS,v,a].mean(axis=0)
                rows.append([seed,g,name,new[0],new[1],new[0]-ref[0],ref[1]-new[1]])
            joint=np.where(np.isin(a,[1,2]),4,a)
            def delta(z):
                return (z[g,IDS,v,joint,0]-z[g,IDS,v,a,0]).mean()
            d0=delta(bank['ood_y']);dA=delta(days['A']);dB=delta(days['B'])
            oracle=exp.oracle(days['B'][g,:,:,:4,0],8,4)
            limited=days['B'][g,IDS,oracle[0],oracle[1]].mean(axis=0)
            base=days['B'][g,IDS,v,joint].mean(axis=0)
            aopt=exp.oracle(days['A'][g,:,:,:4,0],8,4)
            external=days['B'][g,IDS,aopt[0],aopt[1]].mean(axis=0)
            paired_rows.append([seed,g,d0-dB,dA,dB,base[0]-limited[0],base[0]-external[0],external[1]-base[1]])
    data=pd.DataFrame(rows,columns=['seed','group','rival','unmet','cost','gain_v1','cost_increase_v1'])
    output={}
    for name,z in data.groupby('rival'):
        avg=z.groupby('group').mean(numeric_only=True)
        output[name]={'gain_v1_ci':paired_ci(avg.gain_v1),'cost_v1_ci':paired_ci(avg.cost_increase_v1),'mean_unmet':float(avg.unmet.mean())}
    summary=pd.DataFrame(paired_rows,columns=['seed','group','original_minus_repeat_B','joint_advantage_A','joint_advantage_B','same_B_optimistic_four_action_ceiling_vs_frozen_joint','A_selected_oracle_vs_frozen_joint_on_B','A_selected_oracle_cost_vs_frozen_joint_on_B']).groupby('group').mean()
    return data,output,{c:paired_ci(summary[c]) for c in summary.columns if c!='seed'}


def synthetic_pairs(n,seed,held):
    # Independent NumPy reconstruction of the v1 neural.states benchmark.
    rng=np.random.default_rng(seed);length=10
    pilot=np.repeat(rng.choice([8.,16.,24.,32.],(n,4)),3,axis=1)[:,:length]
    t=np.arange(length)[None,:];soc0=rng.uniform(.35,.92,(n,1));speed=rng.uniform(.006,.018,(n,1))
    soc=np.minimum(.995,soc0+t*speed);cap=rng.uniform(21,33,(n,1));taper=rng.uniform(.68,.85,(n,1))
    noise=rng.normal(0,.2,(n,length))
    def simulate(shift):
        th=np.clip(taper+shift,.60,.94)
        curve=np.maximum(0,1-soc)/(1-th)
        if held:curve=curve**1.45
        actual=np.minimum(pilot,cap*np.minimum(1,curve))
        sen=np.clip(actual+noise,0,35)
        prev=np.pad(sen[:,:-1],((0,0),(1,0)),mode='edge')
        visible=np.stack([pilot/32,prev/32,np.cumsum(prev,axis=1)/320,
                          np.broadcast_to(t/(length-1),(n,length)),np.broadcast_to((208+speed*100)/220,(n,length))],axis=2)
        return visible.astype('float32'),(actual[:,-1]/32).astype('float32')
    x,y=simulate(0);dx,dy=simulate(-.12)
    return np.column_stack([x.reshape(n,-1),(dx-x).reshape(n,-1)]),(dy-y)*32


def patch_checks():
    xt,yt=synthetic_pairs(4096,610,False);x,y=synthetic_pairs(1024,612,True)
    changed=np.abs(y)>.5
    assert changed.sum()==414 and (y[changed]<0).all()
    assert abs(float(np.median(np.abs(y[changed])))-3.8655238)<1e-5
    mod=Ridge(alpha=1.).fit(xt,yt)
    ref={'no_change':np.zeros(len(y)),'fixed_minus_0_1A':np.full(len(y),-.1),
         'visible_pair_ridge':mod.predict(x)}
    rows=[]
    for name,pred in ref.items():
        for label,mask in [('all',np.ones(len(y),bool)),('changed',changed)]:
            da=pred[mask];gt=y[mask]
            rows.append([name,label,len(gt),float(np.abs(da-gt).mean()),float(np.mean((np.sign(da)==np.sign(gt))&(np.abs(da)>.05)))])
    return pd.DataFrame(rows,columns=['control','subset','pairs','mae_change_A','sign_hit_and_move_0_05A'])


def delay_probe(exp):
    template=np.zeros((8,11))
    template[:,0]=np.arange(8)+90;template[:,1]=template[:,0]+56;template[:,2]=52
    template[:,3]=20;template[:,4]=18;template[:,5]=32;template[:,6]=26
    template[:,7]=.76;template[:,9]=.4;template[:,10]=np.arange(8)%3
    maximum=0.
    for seed in range(20):
        views=[]
        for lag in (1,2,3):
            hist=template.copy();hist[:,8]=lag
            out=exp.support_signals(np.random.default_rng(seed),[hist]*7)
            views.append(np.concatenate([np.r_[feature,target] for feature,target in out]))
        maximum=max(maximum,float(np.max(np.abs(np.stack(views)-views[0]))))
    assert maximum==0
    return {'same_7_day_support_and_random_draws':20,'response_lags_tested':[1,2,3],'maximum_feature_or_target_difference':maximum}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--v1',type=Path,required=True);p.add_argument('--futures',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();v1=args.v1.resolve();sys.path.insert(0,str(v1/'src'));import experiment as exp
    bank=np.load(v1/'cache/paired_bank.npz');future=np.load(args.futures)
    panels=pd.read_csv(v1/'results/sim_panels.csv.gz').query("split=='ood' and budget==1").set_index(['seed','group','arm'])
    with threadpool_limits(limits=1):
        raw,comp,summary=compute_competitors(exp,bank,future,read_plans(v1),panels)
        probes=patch_checks()
    raw.to_csv(args.out/'rival_replay.csv.gz',index=False)
    probes.to_csv(args.out/'patch_controls.csv',index=False)
    obj={'published_comparators_on_B':comp,'paired_contrasts':summary,'delay_identifiability':delay_probe(exp)}
    (args.out/'alternative_checks.json').write_text(json.dumps(obj,indent=2,allow_nan=False))
    print(json.dumps(obj,indent=2))

if __name__=='__main__':main()
