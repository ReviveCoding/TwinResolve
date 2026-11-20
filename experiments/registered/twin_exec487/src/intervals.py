from pathlib import Path
import json,sys
import numpy as np,pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
R=Path(__file__).resolve().parents[1];D=R/'data';O=R/'results'
def simulate(s):
    data=[]
    for r in (0,1):
        arr=np.load(D/f'cohort_{s}_{r}.npz')['day'][:,:,0].reshape(-1,11);rg=np.random.default_rng([89911,s,r]);n=len(arr)
        old=rg.choice([8.,16.,24.],n);p=rg.choice([8.,16.,24.,32.],n);levels=rg.uniform(.40,.94,n);cap=arr[:,6]*np.clip(((1-levels)/(1-arr[:,7]))**1.35,.1,1)
        hist=np.clip(np.minimum(old,cap)+rg.normal(0,.5,n),0,old);lag=arr[:,8];w=np.where(lag>0,.50,1.)
        y=np.clip(np.minimum(cap,np.where(p>=old,old+(p-old)*w,p))+rg.normal(0,.65,n),0,p)
        # Only quantities observed before the new direction are passed to the predictor.
        base=np.minimum(p,np.maximum(0,hist+.60*(p-old)));feat=np.c_[old,p,hist,p-old,base,np.abs(hist-old)<1]
        data.append((feat,y,np.arange(n)+r*10000000))
    return [np.concatenate(x) for x in zip(*data)]
def field(role):
    f=np.load(D/'field_fresh.npz');d=np.load(D/'field_predictions.npz');p=d['pred'][list(d['names']).index('physical')][:len(f['role'])];idx=f['role']==role;v=f['static'][idx];y=f['y'][idx,1];prior=p[idx,1];features=np.c_[v[:,0],v[:,1],v[:,3],v[:,2],prior,abs(v[:,3]-v[:,0])<1]
    return features,y,f['trace'][idx]
def fit_eval(tr,ca,te,env):
    X,y,_=tr;C,cy,_=ca;T,ty,group=te;models=[]
    for q in (.05,.95):
        m=HistGradientBoostingRegressor(loss='quantile',quantile=q,max_iter=70,max_leaf_nodes=12,min_samples_leaf=12,random_state=606,early_stopping=False).fit(X,y);models.append(m)
    center=Ridge(alpha=2).fit(X,y-X[:,4]);res=y-(X[:,4]+center.predict(X));lo,hi=np.quantile(res,[.05,.95])
    def get(a,name):
        low,top=(m.predict(a) for m in models);low,top=np.minimum(low,top),np.maximum(low,top)
        anchor=a[:,4];cens=a[:,5].astype(bool);st=a[:,0];end=a[:,1];cur=a[:,2]
        if name=='censored':
            low=np.minimum(anchor,np.maximum(0,cur-1));top=np.where(cens,end,np.minimum(end,cur+1.75));top=np.maximum(low,top)
        if name=='residual':
            cp=anchor+center.predict(a);low=cp+lo;top=cp+hi
        if name in ('inflate','inflateCorrect'):
            width=np.maximum(1.,top-low);low=low-.3*width;top=top+.3*width
        return low,top
    out=[]
    for name in ('quantile','censored','residual','inflate','inflateCorrect'):
        l,u=get(C,name);tl,tu=get(T,name)
        if name=='inflateCorrect':
            # Separate endpoint corrections by pilot direction, calibrated without access to test outcomes.
            for direction in (-1,0,1):
                sel=np.sign(C[:,3])==direction
                if sum(sel)<12:sel=np.ones(len(C),bool)
                use=np.sign(T[:,3])==direction
                tl[use]+=np.quantile(cy[sel]-l[sel],.05);tu[use]+=np.quantile(cy[sel]-u[sel],.95)
        else:
            # Common split-conformal expansion, preserving a deliberately inflated interval.
            err=np.maximum(l-cy,cy-u);q=max(0.,np.quantile(err,min(1.,np.ceil(.90*(len(err)+1))/len(err)),method='higher'))
            tl-=q;tu+=q
        tl,tu=np.clip(np.minimum(tl,tu),0,85),np.clip(np.maximum(tl,tu),0,85);ok=(ty>=tl)&(ty<=tu)
        width=tu-tl;score=width+20*(np.maximum(tl-ty,0)+np.maximum(ty-tu,0))
        point=(tl+tu)/2;cut=np.maximum(0,T[:,2]);regret=np.where((point>cut)!=(ty>cut),abs(ty-cut),0)
        for tag,ix in [('all',np.ones(len(ty),bool)),('pilot_limited',T[:,5]>0),('under_pilot',T[:,5]==0)]:
            if not ix.any():continue
            out.append([f'E.{env}.{name}',tag,ix.sum(),len(np.unique(group[ix])),ok[ix].mean(),width[ix].mean(),score[ix].mean(),regret[ix].mean() if env.startswith('sim') else np.nan])
    return out
if __name__=='__main__':
    rows=fit_eval(simulate(0),simulate(2),simulate(3),'simCensored')+fit_eval(field('train'),field('cal'),field('test'),'fieldObserved')
    pd.DataFrame(rows,columns='id subset observations groups coverage width_A interval_score decision_regret_A'.split()).to_csv(O/'intervals.csv',index=False)
