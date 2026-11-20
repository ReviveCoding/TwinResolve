import itertools,json,os,sys,time,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import ttest_1samp
from sklearn.ensemble import ExtraTreesRegressor
from simulate import ROOT,OLD,ARMS,FACTORS,label
import control
OUT=ROOT/'results';SEEDS=[17,43,97];FAC=np.arange(10,len(ARMS))
def ci(a):
    a=np.asarray(a); ix=np.random.default_rng(849132).integers(len(a),size=(4000,len(a)))
    return np.r_[a.mean(),np.quantile(a[ix].mean(1),[.025,.975])]
def data(part):
    with np.load(ROOT/'inputs'/f'{part}.npz') as f:return dict(f)
def predict(models,d):
    n=len(d['x']);x=d['x'][:,:,0,:].reshape(n*8,-1)
    return np.mean([m.predict(x) for m in models],axis=0).reshape(n,8,len(FAC),2)
def choose(pred,margin):
    gain=pred[...,0].copy();gain[pred[...,1]>.020]=-np.inf
    ix=gain.argmax(-1);return np.where(gain.max(-1)>margin,FAC[ix],1)
def pick(m,ix):
    return m[np.arange(len(m))[:,None],np.arange(8)[None,:],ix]
def v2score(d,models,penalty):
    result={}
    for m in models:
        _,v,a=control.view_and_action(m,d['x'],penalty)
        g=np.arange(len(v))[:,None];c=np.arange(8)[None,:];y=d['v2_y']
        for n,acts in [('v2_selective',a),('matched_joint',np.choose(a,[0,4,4,3])),('matched_shrink_selective',np.choose(a,[0,5,6,3]))]:
            result.setdefault(n,[]).append(y[g,c,v,1,acts])
    return {k:np.mean(s,axis=0) for k,s in result.items()}
def main():
    fit=data('fit');tune=data('tune');m=fit['metrics'];raw=np.stack((m[:,:,1:2,0]-m[:,:,FAC,0],m[:,:,FAC,1]-m[:,:,1:2,1]),axis=-1)
    models=[ExtraTreesRegressor(n_estimators=96,min_samples_leaf=12,max_features=.85,random_state=s,n_jobs=1).fit(fit['x'][:,:,0].reshape(len(m)*8,-1),raw.reshape(len(m)*8,-1)) for s in SEEDS]
    y=tune['metrics'];pre=predict(models,tune);cand=[]
    for b in [0.,.025,.05,.1]:
        t=pick(y,choose(pre,b));gain=ci((y[:,:,1,0]-t[:,:,0]).mean(1));cost=ci((t[:,:,1]-y[:,:,1,1]).mean(1));cand.append([b,*gain,*cost])
    ok=[c for c in cand if c[-1]<=.02];margin=max(ok,key=lambda c:c[1])[0] if ok else np.inf
    fixed=min([1,*FAC],key=lambda i:y[:,:,i,0].mean() if ci((y[:,:,i,1]-y[:,:,1,1]).mean(1))[-1]<=.02 else np.inf)
    (ROOT/'locks/portfolio.json').write_text(json.dumps({'margin':float(margin),'fixed':ARMS[fixed],'candidates':cand,'training':'fit only; completed before final outcome loading'},indent=2))
    prior=control.read('train',OLD/'banks');vmods=[control.train(prior,s) for s in SEEDS];lam=json.loads((OLD/'outputs/controller_lock.json').read_text())['lam']
    summaries=[];contrasts=[];factors=[];head=[];panelrows=[];alloc=[];dist=[];seeds=[];identity=[]
    for part in ['test','stress']:
        d=data(part);M=d['metrics'];n=len(M);idx=choose(predict(models,d),margin)
        extra=v2score(d,vmods,lam)
        derived={'portfolio':pick(M,idx),'dev_fixed':M[:,:,fixed],**{name:M[:,:,i] for i,name in enumerate(ARMS)}}
        allm={**derived,**extra}
        for name,a in allm.items():
            reg=a.mean(1);v=reg.mean(0)
            summaries.append([part,name,n,*v[:6],*(list(v[6:]) if len(v)>6 else [np.nan]*7)])
            panelrows.extend([[part,name,i,*row[:6]] for i,row in enumerate(reg)])
            if a.shape[-1]>6:
                phys=np.max(np.abs((M[:,:,1,0]-a[:,:,0])-(a[:,:,9]-a[:,:,10])));assert phys<1e-7,(name,phys)
                identity.append([part,name,phys])
        refs=['uniform','v2_selective','matched_joint']
        pairs=[('portfolio',r) for r in refs]+[('dev_fixed',r) for r in refs]+[(n,'uniform') for n in ARMS if n!='uniform']
        pairs+= [('v2_selective','matched_joint'),('matched_shrink_selective','matched_joint'),('pulse_read','pulse_blind')]
        for name,ref in pairs:
            a,b=allm[name],allm[ref];D=(b[:,:,0]-a[:,:,0]).mean(1);C=(a[:,:,1]-b[:,:,1]).mean(1);g=ci(D);c=ci(C);frac=(a[:,:,2]-b[:,:,2]).mean()
            contrasts.append([part,name,ref,*g,100*g[0]/b[:,:,0].mean(),*c,frac,np.max(a[:,:,4]),bool(g[0]>=.1 and g[1]>0 and c[2]<=.02 and np.max(a[:,:,4])==0)])
        # Full 2^4 paired factorial, averaged at balanced levels of other factors.
        panel=M[:,:,FAC,0].mean(1)
        for order in range(1,5):
            for cols in itertools.combinations(range(4),order):
                coded=np.array([[(-1,1)[x] for x in bits] for bits in itertools.product(range(2),repeat=4)])
                sign=np.prod(coded[:,cols],axis=1);delta=-2*(panel*sign).mean(axis=1)
                name=' x '.join(['paired','q80','gate','prefix'][c] for c in cols);p=float(ttest_1samp(delta,0).pvalue) if np.std(delta)>0 else 1.
                factors.append([part,name,*ci(delta),p])
        for i,name in enumerate(ARMS):alloc.append([part,name,int((idx==i).sum())])
        for ref in refs:
            case=(allm[ref][:,:,0]-allm['portfolio'][:,:,0]);meta=d['meta'];by=sorted(set(map(tuple,meta[:,:,:2].reshape(-1,2))))
            for h,p in by:
                mask=(meta[:,:,0]==h)&(meta[:,:,1]==p);areas=(case*mask).sum(1)/mask.sum(1);dist.append([part,ref,h,p,*ci(areas)])
        hr=d['headroom'];head.extend([[part,'relaxed_feasible_useful_energy_minus_uniform',*ci((hr[:,:,2]-hr[:,:,1]).mean(1))],[part,'perfect_forecast_policy_minus_uniform',*ci((hr[:,:,3]-hr[:,:,1]).mean(1))],[part,'observed_uniform_unmet_first_future',*ci((hr[:,:,0]-hr[:,:,1]).mean(1))]])
        for i,mo in enumerate(models):
            si=choose(predict([mo],d),margin);m1=pick(M,si);seeds.append([part,SEEDS[i],*ci((M[:,:,1,0]-m1[:,:,0]).mean(1))])
    def save(n,r,c):pd.DataFrame(r,columns=c.split()).to_csv(OUT/(n+'.csv'),index=False)
    save('policy_absolute',summaries,'split arm panels unmet cost met_fraction peak violations solves pulse_command_kwh pulse_steps worst_vehicle recovered_per_ev displaced_per_ev demand_bound_lo demand_bound_hi')
    save('policy_contrasts',contrasts,'split candidate baseline gain ci_lo ci_hi relative_pct cost_add cost_lo cost_hi met_fraction_add violations pass_gate')
    save('panels',panelrows,'split arm panel unmet cost met_fraction peak violations solves')
    F=pd.DataFrame(factors,columns='split component gain lo hi p'.split());F['p_holm']=1.
    for name,g in F.groupby('split'):
        s=g.p.sort_values();F.loc[s.index,'p_holm']=np.minimum(1,np.maximum.accumulate(s.to_numpy()*np.arange(len(s),0,-1)))
    F.to_csv(OUT/'factorial.csv',index=False)
    save('headroom',head,'split quantity estimate lo hi');save('assignment',alloc,'split arm assigned_cases');save('regimes',dist,'split baseline H P gain lo hi');save('selector_seeds',seeds,'split seed gain lo hi');save('energy_identity',identity,'split arm max_abs_error')
if __name__=='__main__':main()
