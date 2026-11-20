"""Freeze train-only selectors, learn query values from out-of-panel predictions, and score pairwise differences."""
import itertools, json
from pathlib import Path
import numpy as np
import joblib
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from banks4 import ROOT,IN,WORK,NAMES,SCALE,FIX,MENU26,read
OUT=ROOT/'results'; SEEDS=(17,43,97); MENUS={38:np.arange(38),26:MENU26}
QUERIES=('dispH','valueH','valueHP')
MODES=('raw','k1','k3','k5','k5_plain','k5_day1')
PEN=(0,.005,.01,.025,.05)
def old_query(x):
    score=x[:,:,0,3]+x[:,:,0,4];q=np.zeros(score.shape,int)
    np.put_along_axis(q,np.argsort(-score,axis=-1,kind='stable')[:,:4],1,axis=-1)
    return q
def flatstate(x):
    n=len(x);views=np.broadcast_to(np.eye(3,dtype='float32'),(n,8,3,3))
    return np.concatenate([x,views],axis=-1).reshape(n*24,-1)
def query_features(x):
    b=x[:,:,0];hours=np.maximum(.2,5*b[...,18]);pressure=35*b[...,20]/hours
    return np.column_stack([b.reshape(-1,b.shape[-1]),pressure.ravel(),(pressure/np.clip(b[...,16],.25,1.1)).ravel(),(b[...,4]*b[...,3]).ravel()])
def first_model(seed=17,trees=68):
    return ExtraTreesRegressor(n_estimators=trees,max_features=.85,min_samples_leaf=18,random_state=seed,n_jobs=1)
def targets(y):return (y[...,:1,0]-y[...,0]).reshape(-1,38)
def exact_old():
    data=np.load(IN/'expanded_train.npz');x=data['x'];y=data['y'];delta=y[:,:,0,None,:2]-y[...,:2];models=[]
    for s in SEEDS:
        ids=np.random.default_rng(s).choice(len(x),len(x),replace=True)
        models.append(first_model(s,56).fit(x[ids].reshape(-1,x.shape[-1]),delta[ids].reshape(-1,76)))
    return models
def old_actions(models,x,q,menu=38):
    r=np.arange(len(x))[:,None];c=np.arange(8);v=np.concatenate([x[r,c,q],q[...,None]],axis=-1)
    sub=MENUS[menu]
    return [sub[m.predict(v.reshape(-1,v.shape[-1])).reshape(len(x),8,38,2)[...,sub,0].argmax(-1)] for m in models]
def risk_targets(gaps,q):
    n=len(q);r=np.arange(n)[:,None];c=np.arange(8)
    ref=gaps[r,c,q,FIX]
    risk=[]
    for i in range(n):
        plus=np.maximum(0.,gaps[i]-ref[i,:,None,None,:,:]).reshape(8,3,38,128)
        top=np.partition(plus,115,axis=-1)[...,115:]
        risk.append((top.sum(-1)-.2*top.min(-1))/12.8)
    return np.asarray(risk).reshape(-1,38)
def ids_for(score,menu,k):
    sub=MENUS[menu]
    selected=sub[np.argsort(-score[:,sub],axis=1,kind='stable')[:,:k]]
    ids=np.column_stack([selected,np.full(len(score),FIX)])
    valid=np.ones_like(ids,bool);valid[:,-1]=~(selected==FIX).any(1)
    return ids,valid
def pair_x(state,score,idx,i,j):
    a=SCALE[i];b=SCALE[j]
    return np.column_stack([state[idx],a,b,a-b,score[idx,i],score[idx,j],score[idx,i]-score[idx,j]]).astype('float32')
def train_pairs(state,score,y,f):
    # Union of candidate pairs nominated independently under each of the two menus.
    L=len(state);pairs=[]
    for menu in MENUS:
        ids,mask=ids_for(score,menu,5)
        for i,j in itertools.combinations(range(ids.shape[1]),2):
            idx=np.flatnonzero(mask[:,i]&mask[:,j]);a,b=ids[idx,i],ids[idx,j]
            pairs.append(np.column_stack([idx,np.minimum(a,b),np.maximum(a,b)]))
    z=np.unique(np.concatenate(pairs),axis=0)
    idx=np.tile(z[:,0],2);a=np.r_[z[:,1],z[:,2]];b=np.r_[z[:,2],z[:,1]]
    X=pair_x(state,score,idx,a,b)
    result={}
    for mode,tar,weight in [('weighted',y,True),('plain',y,False),('day1',f,True)]:
        true=tar[idx,a]-tar[idx,b];bias=score[idx,a]-score[idx,b]
        w=np.clip(np.abs(true)/max(np.mean(np.abs(true)),1e-5),.15,4) if weight else None
        model=HistGradientBoostingRegressor(max_iter=70,max_leaf_nodes=15,min_samples_leaf=65,l2_regularization=2.,learning_rate=.08,early_stopping=False,random_state=583)
        model.fit(X,true-bias,sample_weight=w);result[mode]=model
    return result,len(z)
def train():
    data=read('train',['x','y','gap','first']);x=data['x'];y=data['y'];s=flatstate(x);t=targets(y);risk=risk_targets(data.pop('gap'),old_query(x))
    oof=np.empty((len(s),38));groups=np.repeat(np.arange(len(x)),24)
    for fold,(tr,va) in enumerate(GroupKFold(4).split(s,groups=groups)):
        oof[va]=first_model(884+fold,55).fit(s[tr],t[tr]).predict(s[va])
    model=first_model(634,90).fit(s,t)
    rt=first_model(318,68).fit(s,risk)
    # Predict incremental value of H and P versus no extra history under the OOF first-stage decision.
    choices=oof.argmax(-1).reshape(len(x),8,3)
    u=np.take_along_axis(y[...,0],choices[...,None],axis=-1)[...,0]
    qmodel=ExtraTreesRegressor(n_estimators=110,min_samples_leaf=32,max_features=.80,random_state=671,n_jobs=1)
    qmodel.fit(query_features(x),(u[...,:1]-u[...,1:]).reshape(-1,2))
    pairs,paircount=train_pairs(s,oof,t,targets(data['first']))
    models=dict(model=model,risk=rt,query=qmodel,pairs=pairs,old=exact_old())
    joblib.dump(models,WORK/'models.joblib',compress=2)
    (OUT/'training.json').write_text(json.dumps({'panels':len(x),'states':len(s),'oof_panel_folds':4,'unique_training_pairs':paircount,'old_seeds':SEEDS},indent=2))
    return models
def queries(models,x):
    pred=models['query'].predict(query_features(x)).reshape(len(x),8,2)
    tab={'dispH':old_query(x)}
    for name in ('valueH','valueHP'):
        val=pred[...,0] if name=='valueH' else pred.max(-1)
        views=np.ones(val.shape,int) if name=='valueH' else pred.argmax(-1)+1
        sel=np.argsort(-val,axis=-1,kind='stable')[:,:4];q=np.zeros(val.shape,int)
        np.put_along_axis(q,sel,np.take_along_axis(views,sel,axis=-1),axis=-1);tab[name]=q
    return tab
def re_scores(model,s,b,ids,mask):
    n,m=ids.shape;corr=np.zeros((n,m));count=mask.sum(-1)
    # Symmetrize scores to guarantee paired antisymmetry.
    for a,c in itertools.combinations(range(m),2):
        idx=np.flatnonzero(mask[:,a]&mask[:,c])
        if not len(idx):continue
        ia,ic=ids[idx,a],ids[idx,c]
        ab=pair_x(s,b,idx,ia,ic);ba=pair_x(s,b,idx,ic,ia)
        v=.5*(model.predict(ab)-model.predict(ba))
        corr[idx,a]+=v;corr[idx,c]-=v
    return np.where(mask,np.take_along_axis(b,ids,axis=-1)+corr/count[:,None],-np.inf)
def decisions(models,x):
    s=flatstate(x); b=models['model'].predict(s);risk=models['risk'].predict(s);all_actions={}
    for menu in MENUS:
        for mode in MODES:
            if mode=='raw':
                ids=np.broadcast_to(MENUS[menu],(len(s),menu));score=b[:,MENUS[menu]]
            else:
                k=int(mode[1]);ids,mask=ids_for(b,menu,k)
                key='plain' if 'plain' in mode else 'day1' if 'day1' in mode else 'weighted'
                score=re_scores(models['pairs'][key],s,b,ids,mask)
            tail=np.take_along_axis(risk,ids,axis=-1)
            for penalty in PEN:
                j=np.argmax(score-penalty*tail,axis=-1)
                all_actions[(menu,mode,penalty)]=ids[np.arange(len(s)),j].reshape(len(x),8,3)
    return all_actions
def outcome(data,q,a):
    g=np.arange(len(q))[:,None];c=np.arange(8)
    return data[g,c,q,a]
def applied(acts,q):
    return np.take_along_axis(acts,q[...,None],axis=-1)[...,0]
def key(k):return '|'.join(map(str,k))
def base_samples(m,x):
    q=old_query(x);fixed=np.full(q.shape,FIX)
    out={'fixed':[(q,fixed)],'old38':[(q,a) for a in old_actions(m['old'],x,q)],'old26':[(q,a) for a in old_actions(m['old'],x,q,26)]}
    return out
def stage(stage,models):
    x=read(stage,['x'])['x'];qs=queries(models,x);acts=decisions(models,x)
    policies=base_samples(models,x)
    for (menu,mode,pen),a in acts.items():
        for qname,q in qs.items():policies[key((menu,qname,mode,pen))]=[(q,applied(a,q))]
    # Store planned actions independent of final outcomes for audits and to support latency replay.
    np.savez_compressed(WORK/(stage+'_decisions.npz'),**{k:np.array(v,dtype='int8') for k,v in policies.items()})
    return policies,qs,acts
