"""Keep held-out office site separate from previously sampled JPL. Pair all CIs by week."""
from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1];D=R/'data';O=R/'results'
f=np.load(D/'field_fresh.npz');z=np.load(D/'field_predictions.npz');y=f['y'];pred=z['pred'][:,:len(y)];labels=list(z['names']);prior=pred[labels.index('physical')];st=f['static'];res=[];sd=[];diffrows=[]
for env,mask in [('futureWeeks',f['role']=='test'),('unseenSite',f['site']=='office_01'),('transferJPL',f['site']=='jpl')]:
    sessions,ix=np.unique(f['trace'][mask],return_inverse=True);weeks=np.array([f['week'][mask][np.flatnonzero(ix==j)[0]] for j in range(len(sessions))]);uw,widx=np.unique(weeks,return_inverse=True);n=len(uw)
    grp=np.array([np.flatnonzero(ix==j) for j in range(len(sessions))],dtype=object);base=np.abs(prior[mask]-y[mask]).mean(1);b=np.bincount(ix,weights=base)/np.bincount(ix)
    cnt=np.bincount(widx);w=np.random.default_rng(465003).multinomial(n,[1/n]*n,10000);den=w@cnt
    for l,p in zip(labels,pred):
        err=abs(p[mask]-y[mask]);ses=np.bincount(ix,weights=err.mean(1))/np.bincount(ix);g=b-ses
        boot=w@np.bincount(widx,weights=ses)/den;boost=w@np.bincount(widx,weights=g)/den
        pp=np.c_[st[mask,3],p[mask],prior[mask,2],prior[mask,2],prior[mask,2]];ah=np.trapezoid(pp,[0,4,12,24,60,120,300],axis=1)/3600
        valid=np.isfinite(f['ah5'][mask]);ae=np.abs(ah[valid]-f['ah5'][mask][valid]);id=f'F.{env}.{l}'
        res.append(dict(id=id,n_events=int(mask.sum()),n_sessions=len(sessions),n_weeks=n,mae_A=ses.mean(),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),gain_vs_phys=g.mean(),gain_lo=np.quantile(boost,.025),gain_hi=np.quantile(boost,.975),mae4=err[:,0].mean(),mae12=err[:,1].mean(),mae24=err[:,2].mean(),five_min_n=valid.sum(),five_min_Ah=ae.mean() if len(ae) else np.nan,five_min_kWh_208V=.208*ae.mean() if len(ae) else np.nan))
        sd.extend([[id,s,w0,z] for s,w0,z in zip(sessions,weeks,ses)])
        for tag,sub in [('rise',st[mask,2]>0),('fall',st[mask,2]<0),('censored',abs(st[mask,3]-st[mask,0])<1),('delayed_history',f['seq'][mask,:,-1].max(1)>=4)]:
            if sub.any():diffrows.append([id,tag,int(sub.sum()),err[sub].mean()])
pd.DataFrame(res).to_csv(O/'field.csv',index=False);pd.DataFrame(sd,columns='id trace week mae_A'.split()).to_csv(O/'field_session.csv.gz',index=False);pd.DataFrame(diffrows,columns='id subgroup n_events event_mae_A'.split()).to_csv(O/'field_subgroups.csv',index=False)
