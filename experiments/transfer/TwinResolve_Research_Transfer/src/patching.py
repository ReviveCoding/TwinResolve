"""Balanced internal-state interventions against the unmodified continuous ACN-Sim battery."""
import json,sys,warnings
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from common import OUT,interval
try:import pkg_resources
except ImportError:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        from pip._vendor import pkg_resources
    sys.modules.setdefault('pkg_resources',pkg_resources)
from acnref.acnsim.models.battery import Linear2StageBattery

def data(n,seed,balanced):
    rng=np.random.default_rng(seed)
    sign=np.repeat([-1,0,1],n//3) if balanced else rng.choice([-1,0,1],n)
    rng.shuffle(sign)
    xs=[]; donors=[];labels=[];truth=[];yd=[]
    for change in sign:
        cap=rng.uniform(32,72);state=rng.uniform(.48,.95)
        lev=rng.uniform(.62,.83);alter=np.clip(lev+change*rng.uniform(.06,.16),.43,.96)
        amp=rng.uniform(20,34);command=rng.choice([8.,16.,24.,32.],9,p=[.08,.20,.32,.4])
        # Only the measurement noise and the control are common to the pair.
        noise=rng.normal(0,.14,8);pair=[]
        for transition in [lev,alter]:
            battery=Linear2StageBattery(cap,cap*state,amp*.208,noise_level=0,transition_soc=transition)
            yy=np.array([battery.charge(p,208,5) for p in command])
            measured=np.maximum(0,yy[:8]+noise)
            pair.append((np.r_[command/32,measured/32,np.cumsum(measured)[[3,7]]/256],yy[-1]))
        xs.append(pair[0][0]);donors.append(pair[1][0]);truth.append(pair[0][1]);yd.append(pair[1][1]);labels.append(lev)
    return [np.array(v) for v in [xs,donors,truth,yd,labels,sign]]

def run():
    x,d,y,yd,l,_=data(4096,1059174,False)
    a,b,z,zz,ltest,assigned=data(1536,1059175,True);tar=zz-z
    ridge=Ridge(alpha=2).fit(np.column_stack([x,d,d-x]),yd-y)
    r=ridge.predict(np.column_stack([a,b,b-a]))
    preds={k:[] for k in ['no_change','observable_ridge','full_donor','target_direction','random_mean','sham']}
    directions=[];original=[]
    for seed in [17,43,97]:
        sc=StandardScaler().fit(x);xc=sc.transform(x)
        model=MLPRegressor(hidden_layer_sizes=(40,24),alpha=.002,batch_size=128,learning_rate_init=.003,
                           max_iter=160,early_stopping=False,random_state=seed,tol=1e-6,n_iter_no_change=25)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',ConvergenceWarning);model.fit(xc,y/32)
        def hidden(f):
            v=sc.transform(f)
            for w,t in zip(model.coefs_[:-1],model.intercepts_[:-1]):v=np.maximum(0,v@w+t)
            return v
        def out(h):return (h@model.coefs_[-1]+model.intercepts_[-1]).ravel()*32
        tr=hidden(x);ha=hidden(a);hb=hidden(b);yp=out(ha)
        np.testing.assert_allclose(yp,model.predict(sc.transform(a))*32,atol=1e-9)
        rp=Ridge(alpha=3).fit(tr,l);v=rp.coef_;v=v/np.linalg.norm(v)
        def apply(direction,don=hb):
            return out(ha+((don-ha)@direction)[:,None]*direction[None,:])-yp
        target=apply(v);rng=np.random.default_rng(83843+seed)
        rand=rng.normal(size=(64,ha.shape[1]));rand/=np.linalg.norm(rand,axis=1,keepdims=True)
        randompred=np.stack([apply(k) for k in rand])
        for j,p in enumerate(randompred):
            directions.append([seed,j,np.mean(abs(p-tar)),np.mean(abs(p[abs(tar)>.5]-tar[abs(tar)>.5]))])
        # For the random comparator average losses across directions, never average predictions into a stronger ensemble.
        for name,p in [('no_change',np.zeros_like(tar)),('observable_ridge',r),('full_donor',out(hb)-yp),
                       ('target_direction',target),('random_mean',randompred),('sham',apply(v,ha))]:
            preds[name].append(np.atleast_2d(p))
        original.append(float(np.mean(abs(yp-z))))
    rows=[];effects=[];per=[]
    masks={'all':np.ones(len(tar),bool),'assigned_increase':assigned==1,'assigned_decrease':assigned==-1,'assigned_null':assigned==0,
           'actual_positive':tar>.05,'actual_negative':tar<-.05,'actual_null':abs(tar)<=.05,'large_change':abs(tar)>.5}
    err={}
    for name,raw in preds.items():
        vals=np.concatenate(raw,axis=0);err[name]=abs(vals-tar).mean(0)
        for sl,m in masks.items():
            if not m.any():continue
            e=abs(vals[:,m]-tar[m]);achieved=(np.sign(vals[:,m])==np.sign(tar[m]))&(abs(vals[:,m])>.05)
            rows.append([name,sl,int(m.sum()),e.mean(),(e>2).mean(),achieved.mean() if sl not in ['assigned_null','actual_null'] else np.nan,np.mean(abs(vals[:,m]))])
        for j,v in enumerate(err[name]):per.append([j,name,assigned[j],tar[j],v])
    for ca,cb in [('target_direction','random_mean'),('full_donor','observable_ridge'),('target_direction','observable_ridge'),('full_donor','no_change')]:
        for sl in ['all','actual_positive','actual_negative','large_change']:
            m=masks[sl];effects.append([ca,cb,sl,*interval((err[cb]-err[ca])[m])])
    pd.DataFrame(rows,columns=['method','subset','pairs','delta_MAE_A','error_gt2A','direction_with_movement','mean_abs_prediction_A']).to_csv(OUT/'T9_patch.csv',index=False)
    pd.DataFrame(directions,columns=['seed','direction','all_MAE_A','large_MAE_A']).to_csv(OUT/'T9_random_directions.csv',index=False)
    pd.DataFrame(effects,columns=['method','baseline','subset','mae_gain','lo','hi']).to_csv(OUT/'T9_paired.csv',index=False)
    pd.DataFrame(per,columns=['pair','method','assigned','reference_delta_A','abs_error_A']).to_csv(OUT/'T9_pairs.csv.gz',index=False)
    (OUT/'patch_audit.json').write_text(json.dumps(dict(original_predictor_MAE_A=original,actual_counts={k:int(v.sum()) for k,v in masks.items()},upstream_class='acnportal Linear2StageBattery continuous',train_pairs=4096,test_pairs=1536),indent=2))
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
