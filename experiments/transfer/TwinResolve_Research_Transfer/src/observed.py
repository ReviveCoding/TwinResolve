"""T1-T5. Reproducible chronological evaluation on real ACN archives, with no future information in predictors."""
import sys, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor,HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss
from common import ROOT, OUT, grouped_effect, interval_score
from threadpoolctl import threadpool_limits

def reg(loss='squared_error',quantile=None):
    return HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=10,min_samples_leaf=24,l2_regularization=2,loss=loss,quantile=quantile,random_state=17,early_stopping=False)

def currents(strong=False,return_windows=False):
    idx=pd.read_json(ROOT/'inputs/trace_sampling.json')
    records=[];audit=[]
    for z in idx[idx.period.astype(str)<'2021'].itertuples():
        p=ROOT/'inputs/traces'/(z.digest+'.gz')
        if not p.exists():audit.append((z.site,z.period,'missing',0));continue
        d=pd.read_csv(p)
        t=pd.to_datetime(d.iloc[:,0],utc=True,format='mixed')
        times=(t-t.min()).dt.total_seconds().to_numpy(); ix=np.argsort(times)
        t=times[ix];c=d['Charging Current (A)'].to_numpy()[ix]
        if len(t)<4 or (t[-1]>86400*6):audit.append((z.site,z.period,'ineligible',0));continue
        nb=int(t[-1]//300)+1
        dur=np.zeros(nb); amps=np.zeros(nb)
        for a,b,amp in zip(t,t[1:],c):
            if not (0<b-a<=600 and np.isfinite(amp) and 0<=amp<=100):continue
            for k in range(int(a//300),int((b-1e-7)//300)+1):
                seconds=min(b,(k+1)*300)-max(a,k*300)
                dur[k]+=seconds;amps[k]+=seconds*amp
        observed=np.divide(amps,dur,out=np.full(nb,np.nan),where=dur>=240)
        cum=np.cumsum(np.nan_to_num(observed)*dur/3600)
        known=np.cumsum(np.where(np.isfinite(observed),dur,0))/300
        n=0
        for j in range(5,nb-6):
            if not np.isfinite(observed[j-5:j+7]).all():continue
            prev=observed[j-5:j+1]; targets=observed[j+np.array([1,3,6])]
            records.append([z.site,z.period,z.week,z.digest,(j+1)*5,cum[j],known[j],*prev,*targets]);n+=1
        audit.append((z.site,z.period,'usable' if n else 'no_common_windows',n))
    A=pd.DataFrame(records,columns=['site','period','week','trace','elapsed','Ah','covered',*[f'i{i}' for i in range(6)],'h1','h3','h6'])
    if return_windows:return A
    pd.DataFrame(audit,columns=['site','period','status','windows']).groupby(['site','period','status']).windows.agg(['size','sum']).to_csv(OUT/'trace_audit.csv')
    if strong:
        t=A.site.eq('caltech')&A.period.eq('2019-05-01');e=A.period.eq('2020-02-01')
        f=A[[f'i{i}' for i in range(6)]+['elapsed']].to_numpy();y1=A.h1.to_numpy()
        audit_model={'train_count':int(t.sum()),'fraction_exact_zero_5min':float((y1[t]==0).mean()),'train_median':float(np.median(y1[t]))}
        for label,loss in [('absolute','absolute_error'),('square','squared_error')]:
            v=reg(loss).fit(f[t],y1[t]).predict(f[e])
            audit_model[label]=[float(v.min()),float(v.max()),len(np.unique(np.round(v,8)))]
        (OUT/'D1_learner_audit.json').write_text(json.dumps(audit_model,indent=2))
    lag=A[[f'i{i}' for i in range(6)]].to_numpy()
    wall=A.elapsed.to_numpy()
    clock=np.column_stack([A.Ah.to_numpy(), A.Ah.to_numpy()/np.maximum(A.covered.to_numpy()/12,.1)])
    tr=A.site.eq('caltech') & A.period.eq('2019-05-01')
    # Prefix-only state. The last measurement precedes every forecasted bin.
    rows=[];eff=[]
    for steps in [1,3,6]:
        y=A['h'+str(steps)].to_numpy()
        prior=np.clip(lag[:,-1]+steps*np.median(np.diff(lag[:,-4:],axis=1),axis=1),0,np.maximum(2.,1.1*lag.max(1)))
        base=np.column_stack([lag,wall])
        perm=np.random.default_rng(650+steps)
        shuffled=clock.copy()
        for _,g in A.groupby(['site','period']):shuffled[g.index]=clock[perm.permutation(g.index)]
        pred={'persistence':lag[:,-1],'physics':prior}
        for name,x,offset in [('wall',base,0),('clock_only',np.column_stack([lag,clock]),0),
                               ('wall_clock',np.column_stack([base,clock]),0),('clock_shuffled',np.column_stack([base,shuffled]),0),
                               ('direct_matched',np.column_stack([base,prior]),0),('hybrid',np.column_stack([base,prior]),prior),
                               ('direct_clock_matched',np.column_stack([base,clock,prior]),0),('hybrid_clock',np.column_stack([base,clock,prior]),prior)]:
            m=reg('squared_error' if strong else 'absolute_error').fit(x[tr],(y-offset)[tr])
            pred[name]=np.clip(m.predict(x)+offset,0,90)
        if strong:
            for label,x,off in [('ridge_wall',base,0),('ridge_clock',np.column_stack([base,clock]),0),('ridge_hybrid',np.column_stack([base,clock,prior]),prior)]:
                model=make_pipeline(StandardScaler(),Ridge(alpha=12)).fit(x[tr],(y-off)[tr])
                pred[label]=np.clip(model.predict(x)+off,0,90)
        for site in ['caltech','jpl']:
            en=A.site.eq(site)&A.period.eq('2020-02-01')
            for sl,mask in [('all',en),('transition',en&(abs(lag[:,-1]-lag[:,-2])>=2)),('stable',en&(abs(lag[:,-1]-lag[:,-2])<2))]:
                if not mask.any():continue
                for name,p in pred.items():
                    er=abs(p[mask]-y[mask])
                    rows.append([site,steps*5,sl,name,len(er),A.loc[mask,'trace'].nunique(),er.mean(),(er>2).mean(),np.quantile(er,.95)])
                for left,right in ([('ridge_clock','ridge_wall'),('ridge_hybrid','persistence')] if strong else [])+[('wall_clock','wall'),('clock_only','wall'),('wall_clock','clock_shuffled'),('hybrid','direct_matched'),('hybrid_clock','direct_clock_matched'),('hybrid_clock','persistence')]:
                    u=abs(pred[left][mask]-y[mask]);v=abs(pred[right][mask]-y[mask])
                    eff.append([site,steps*5,sl,left,right,*grouped_effect(v-u,A.loc[mask,'trace']),*grouped_effect((v>2).astype(float)-(u>2),A.loc[mask,'trace'])])
    pd.DataFrame(rows,columns=['site','horizon_min','slice','model','windows','sessions','mae_A','rate_error_gt2A','q95_abs_A']).to_csv(OUT/('D1_current.csv' if strong else 'T1_T2_current.csv'),index=False)
    pd.DataFrame(eff,columns=['site','horizon_min','slice','method','baseline','mae_gain','lo','hi','tail_rate_gain','tail_lo','tail_hi']).to_csv(OUT/('D1_paired.csv' if strong else 'T1_T2_paired.csv'),index=False)

def sessions(path):
    frames=[]
    for f in sorted(Path(path).glob('*.csv.gz')):
        site,period=f.name.split('_')[:2]
        if site=='jpl' and period!='2021-05-01':continue
        d=pd.read_csv(f); d['site']=site;d['period']=period
        for c in ['arrival','departure']:d[c]=pd.to_datetime(d[c],utc=True,format='mixed')
        d['duration']=(d.departure-d.arrival).dt.total_seconds()/60
        end=pd.Timestamp(f.name.split('_')[2].split('.')[0],tz='America/Los_Angeles')+pd.Timedelta(days=1)
        d=d[(d.duration>0)&(d.departure<end)]
        frames.append(d)
    a=pd.concat(frames,ignore_index=True).drop_duplicates('session_id').reset_index(drop=True)
    local=a.arrival.dt.tz_convert('America/Los_Angeles')
    a['hour']=local.dt.hour+local.dt.minute/60
    a['dow']=local.dt.weekday;a['week']=local.dt.tz_localize(None).dt.to_period('W').astype(str)
    a['sin']=np.sin(a.hour*np.pi/12);a['cos']=np.cos(a.hour*np.pi/12)
    a['cut']=np.where(a.period=='2019-05-01','tr',np.where(a.period=='2019-09-01','dev',np.where(a.period=='2020-02-01','cal','test')))
    # Maintain an online station history from strictly completed sessions, including on the new site.
    # This does not update model parameters. Future labels or unfinished sessions never enter a feature.
    a['hist_d']=np.nan;a['hist_n']=0.
    for _,g in a.groupby(['site','station_id']):
        b=g.sort_values('departure')
        times=b.departure.astype('int64').to_numpy(); start=g.arrival.astype('int64').to_numpy()
        n=np.searchsorted(times,start,side='left');hist=b.duration.clip(upper=1440).to_numpy()
        for row,count in zip(g.index,n):
            if count:a.loc[row,'hist_d']=np.median(hist[max(0,count-15):count])
        a.loc[g.index,'hist_n']=np.log1p(n)
    return a

def reliability(a):
    # Station history is optional. Mask patterns are paired, hashing ex-ante session identifiers.
    obs=a[['sin','cos','dow']].to_numpy();hist=a[['hist_d','hist_n']].fillna(-1).to_numpy()
    idx=[];X=[];H=[];yy=[]
    for minutes in [0,60,120,240,360,480]:
        ok=a.duration.to_numpy()>minutes
        idx.append(np.flatnonzero(ok));X.append(np.column_stack([obs[ok],np.full(ok.sum(),minutes)]));H.append(hist[ok]);yy.append(a.duration.to_numpy()[ok]<=minutes+60)
    ii=np.concatenate(idx);x=np.vstack(X);h=np.vstack(H);y=np.concatenate(yy);c=a.iloc[ii].reset_index(drop=True)
    tr=c.cut.eq('tr'); dv=c.cut.eq('dev');ca=c.cut.eq('cal')
    codes=c.session_id.map(lambda v:int(hashlib.sha256(('m|'+v).encode()).hexdigest()[:8],16)/2**32).to_numpy()
    def classifier():return HistGradientBoostingClassifier(max_iter=75,max_leaf_nodes=12,l2_regularization=3,random_state=17,early_stopping=False)
    pop=classifier().fit(x[tr],y[tr]);full=classifier().fit(np.column_stack([x,h])[tr],y[tr])
    simple=make_pipeline(StandardScaler(),LogisticRegression(max_iter=300)).fit(x[tr],y[tr])
    def calibrate(p,mask):
        z=np.log(np.clip(p,1e-5,1-1e-5)/np.clip(1-p,1e-5,1))[:,None]
        m=LogisticRegression(C=40,max_iter=200).fit(z[mask],y[mask]);return m.predict_proba(z)[:,1]
    p0=calibrate(pop.predict_proba(x)[:,1],ca);pl=calibrate(simple.predict_proba(x)[:,1],ca)
    def pfull(hh):return full.predict_proba(np.column_stack([x,hh]))[:,1]
    clean=calibrate(pfull(h),ca)
    # Fix routing using pre-confirmation development, and calibrate each frozen full/scarce channel.
    pc=pfull(h);z=np.log(np.clip(pc,1e-5,1-1e-5)/np.clip(1-pc,1e-5,1))[:,None]
    scale=LogisticRegression(C=40).fit(z[ca],y[ca])
    eligible=(h[:,0]>=0)
    w=min([0,.25,.5,.75,1],key=lambda t:np.mean((t*clean[dv&eligible]+(1-t)*p0[dv&eligible]-y[dv&eligible])**2))
    pfallback=min({'pop':p0,'logit':pl},key=lambda k:np.mean(({'pop':p0,'logit':pl}[k][dv]-y[dv])**2))
    fallback={'pop':p0,'logit':pl}[pfallback]
    out=[];eff=[]
    for prob in [0.,.5,1.]:
        off=(codes<prob)|~eligible; hm=h.copy();hm[off]=[-1,0]
        q=pfull(hm);z=np.log(np.clip(q,1e-5,1-1e-5)/np.clip(1-q,1e-5,1))[:,None]
        always=scale.predict_proba(z)[:,1]
        pred={'logit':pl,'population':p0,'always_full':always,'availability_gate':np.where(off,fallback,w*clean+(1-w)*p0)}
        for site in ['caltech','jpl']:
            mask=c.cut.eq('test')&c.site.eq(site);yt=y[mask]
            for name,p in pred.items():
                p=p[mask];cuts=np.minimum((10*p).astype(int),9)
                ece=sum((cuts==k).mean()*abs(p[cuts==k].mean()-yt[cuts==k].mean()) for k in np.unique(cuts))
                out.append([site,prob,name,len(p),c.loc[mask,'session_id'].nunique(),np.mean((p-yt)**2),log_loss(yt,p),ece])
            for comp in ['population','always_full','logit']:
                d=(pred[comp][mask]-yt)**2-(pred['availability_gate'][mask]-yt)**2
                eff.append([site,prob,comp,*grouped_effect(d,c.loc[mask,'week'])])
    pd.DataFrame(out,columns=['site','mask_fraction','method','decisions','sessions','brier','logloss','ece10']).to_csv(OUT/'T5_reliability.csv',index=False)
    pd.DataFrame(eff,columns=['site','mask_fraction','baseline','gate_brier_gain','lo','hi']).to_csv(OUT/'T5_paired.csv',index=False)
    return {'full_weight_if_history':w,'fallback':pfallback}

def bands(a,lookup_only=False):
    out=[];eff=[];locks={}; lookup={}
    for endpoint in ['duration','requested_energy (kWh)']:
        b=a if endpoint=='duration' else a[a.claimed & (a[endpoint]>0)&a[endpoint].notna()]
        b=b.reset_index(drop=True);y=b[endpoint].to_numpy();x=b[['sin','cos','dow']].to_numpy()
        tr=b.cut.eq('tr').to_numpy();dev=b.cut.eq('dev').to_numpy();ca=b.cut.eq('cal').to_numpy()
        # Development evaluates each endpoint candidate before calibrating final bands.
        quant=[.1,.5,.9];candidates=[]
        candidates.append(np.sort(np.column_stack([reg('quantile',q).fit(x[tr],y[tr]).predict(x) for q in quant]),axis=1))
        candidates.append(np.tile(np.quantile(y[tr],quant),(len(b),1)))
        code=(b.hour//3).astype(int)*2+(b.dow>=5).astype(int)
        partial=np.tile(np.quantile(y[tr],quant),(len(b),1))
        for c in code.unique():
            sub=tr&(code==c)
            if sub.sum()>=12:partial[code==c]=np.quantile(y[sub],quant)
        candidates.append(partial)
        P=np.stack(candidates,axis=1)
        per=[]
        for q,k in zip(quant,range(3)):
            u=y[dev,None]-P[dev,:,k]
            per.append(np.mean(np.maximum(q*u,(q-1)*u),axis=0))
        weights=1/np.maximum(np.array(per).T,1e-9)**2;weights/=weights.sum(0)
        fused=np.sum(P*weights,axis=1)
        baseid=int(np.argmin([interval_score(y[dev],z[dev]).mean() for z in candidates]));base=candidates[baseid]
        lo=fused[:,0]-np.sum(weights[:,0]*np.maximum(fused[:,0,None]-P[:,:,0],0),axis=1)
        hi=fused[:,2]+np.sum(weights[:,2]*np.maximum(P[:,:,2]-fused[:,2,None],0),axis=1)
        inflated=np.column_stack([np.maximum(0,lo),fused[:,1],hi])
        def correct(z):
            outs=z.copy()
            # Cross-condition endpoint correction. Calibration labels only. Opposite edges fit independently.
            coarse=(b.hour//6).astype(int).to_numpy()
            for c in np.unique(coarse):
                k=ca&(coarse==c)
                if k.sum()<35:k=ca
                for aidx,q in [(0,.1),(2,.9)]:outs[coarse==c,aidx]+=np.quantile(y[k]-z[k,aidx],q)
            outs[:,0]=np.clip(outs[:,0],0,outs[:,1]);outs[:,2]=np.maximum(outs[:,2],outs[:,1])
            return outs
        conf=np.quantile(np.maximum(base[ca,0]-y[ca],y[ca]-base[ca,2]),min(1,np.ceil(.8*(ca.sum()+1))/ca.sum()),method='higher')
        split=np.column_stack([np.maximum(0,base[:,0]-max(0,conf)),base[:,1],base[:,2]+max(0,conf)])
        variants={'strong_single':base,'fused':fused,'inflation':inflated,'correction_only':correct(fused),'abc':correct(inflated),'split_calibration':split}
        for name,z in zip(['conditional_gbdt','train_marginal','hour_weekend'],candidates):variants[name]=z
        locks[endpoint]={'single':['conditional_gbdt','train_marginal','hour_weekend'][baseid],'confidence_weights':weights.tolist(),'split_radius':float(conf)}
        if lookup_only:
            zz=b.cut.eq('lookup').to_numpy()
            lookup[endpoint]={n:z[zz] for n,z in variants.items()}
            continue
        for site in ['caltech','jpl']:
            ok=b.cut.eq('test')&b.site.eq(site)
            for key,z in variants.items():
                zz=z[ok]; yy=y[ok];below=yy<zz[:,0];above=yy>zz[:,2]
                out.append([site,endpoint,key,len(yy),interval_score(yy,zz).mean(),np.mean(~(below|above)),np.mean(zz[:,2]-zz[:,0]),below.mean(),above.mean(),np.mean(abs(zz[:,1]-yy))])
            for name,comp in [('fused','strong_single'),('abc','inflation'),('abc','correction_only'),('abc','strong_single'),('abc','split_calibration')]:
                d=interval_score(y[ok],variants[comp][ok])-interval_score(y[ok],variants[name][ok])
                eff.append([site,endpoint,name,comp,*grouped_effect(d,b.loc[ok,'week'])])
    if lookup_only:return lookup
    pd.DataFrame(out,columns=['site','endpoint','method','sessions','interval_score','coverage','width','early_miss','late_miss','median_MAE']).to_csv(OUT/'T3_T4_intervals.csv',index=False)
    pd.DataFrame(eff,columns=['site','endpoint','method','baseline','score_gain','lo','hi']).to_csv(OUT/'T3_T4_paired.csv',index=False)
    return locks

if __name__=='__main__':
    with threadpool_limits(limits=1):
        if sys.argv[1] in ('current','current_strong'):currents(sys.argv[1]=='current_strong')
        else:
            d=sessions(sys.argv[2]);d.groupby(['cut','site']).size().rename('sessions').to_csv(OUT/'session_counts.csv')
            (OUT/'real_choices.json').write_text(json.dumps(dict(availability=reliability(d),band_weights=bands(d)),indent=2))
