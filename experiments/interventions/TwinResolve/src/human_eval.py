"""Uses the same finite set of prespecified history features across language and statistical models."""
import json
import numpy as np,pandas as pd
from scipy.special import expit,logsumexp
from sklearn.linear_model import LogisticRegression
from people_data import ROOT,R,people,nrel,hashnum
from observations import ratio_ci
from pathlib import Path
def fitted(train,y,features):
    return LogisticRegression(C=1,max_iter=250).fit(features[train],y[train]).predict_proba(features)[:,1]
def calc_head(H,L,T,items,y,train,dates,losses,kind,seed,save_as=None):
    # Exact next-token SFT for the two trainable output rows. Other vocabulary logits are frozen
    # and enter the full normalizer through logsumexp. Frozen context forwards are reused losslessly.
    rng=np.random.default_rng(seed);dim=H.shape[1];rank=16;A=rng.normal(0,.006,(dim,rank));B=np.zeros((rank,2))
    wa=np.zeros_like(A);va=wa.copy();wb=np.zeros_like(B);vb=wb.copy();seen_tokens=0;answer_tokens=0
    units=np.flatnonzero(train);eligible=units.copy()
    if kind!='random':
        weight=losses[units] if kind=='error' else dates[units]
        eligible=units[np.argsort(-weight,kind='stable')[:max(1,len(units)//2)]]
    # The same number of response examples per step and exactly matched prompt-length distribution
    # across curricula. When a stratum lacks a priority candidate it falls back to the full stratum.
    lengths=T[items];buckets={n:units[lengths[units]==n] for n in np.unique(lengths[units])}
    preferred={n:np.intersect1d(g,eligible) for n,g in buckets.items()}
    sampler=np.random.default_rng(seed+481)
    sizes=np.unique(lengths[units]+1);reachable=np.zeros(4097,bool);reachable[0]=True
    for t in range(1,4097):
        coins=sizes[sizes<=t]
        if len(coins):reachable[t]=reachable[t-coins].any()
    if not reachable[4096]:raise ValueError("Exact 4096-token update cannot be constructed")
    for step in range(1,129):
        need=4096;bl=[]
        while need:
            feasible=sizes[sizes<=need];feasible=feasible[reachable[need-feasible]]
            n=int(sampler.choice(feasible));pool=preferred[n-1] if len(preferred[n-1]) else buckets[n-1]
            bl.append(rng.choice(pool));need-=n
        bs=np.asarray(bl);answer_tokens+=len(bs)
        ii=items[bs];xx=H[ii];ff=xx@A;adj=ff@B;z=L[ii,:2]+adj
        zz=np.column_stack([z,L[ii,2]]);pr=np.exp(zz-logsumexp(zz,axis=1)[:,None])[:,:2]
        pr[np.arange(len(ii)),1-y[bs]]-=1;dz=np.clip(pr,-1,1)/len(ii)
        da=xx.T@(dz@B.T);db=ff.T@dz
        wa=.9*wa+.1*da;va=.999*va+.001*da**2;wb=.9*wb+.1*db;vb=.999*vb+.001*db**2
        lr=.0009*np.sqrt(1-.999**step)/(1-.9**step)
        A-=lr*wa/(np.sqrt(va)+1e-8);B-=lr*wb/(np.sqrt(vb)+1e-8)
        seen_tokens+=int((T[ii]+1).sum())
    s=L[:,:2]+(H@A)@B
    assert seen_tokens==524288
    if save_as:
        path=ROOT/'inputs/adapters';path.mkdir(exist_ok=True)
        np.savez_compressed(path/f'{save_as}_{kind}_{seed}.npz',A=A.astype('f'),B=B.astype('f'))
    return expit(s[:,0]-s[:,1]),seen_tokens,answer_tokens
def run():
    keys=pd.read_csv(R/'prompt_index.csv');out=pd.read_csv(R/'qwen_forward.csv')
    assert len(keys)==len(out) and (out['index']==keys['index']).all()
    H=np.fromfile(R/'qwen_hidden.bin',np.float32).reshape(len(keys),-1).astype(float)
    assert H.shape[1]==int(out.dim.iloc[0]) and np.isfinite(H).all() and (np.linalg.norm(H,axis=1)>0).all()
    L=out[['logit_A','logit_B','logsumexp_others']].to_numpy();frames=[];deltas=[];fits=[];router=[];duration=[];strong_rows=[]
    for domain,df in [('public_retest',people()),('EV_NREL',nrel())]:
        df=df.reset_index(drop=True);tr=(df.cut=='train').to_numpy();ca=(df.cut=='cal').to_numpy();te=(df.cut=='test').to_numpy();y=df.y.to_numpy(int);g=df.group
        if domain=='public_retest':
            f=pd.get_dummies(df[['task','prev','aux']].astype(str),dtype=float).to_numpy();value=1/np.maximum(.01,df.task.map(df.loc[tr,'task'].value_counts(normalize=True)).to_numpy())
        else:
            f=pd.get_dummies(df[['daypart','plan','past']].astype(str),dtype=float).to_numpy();value=df.kwh_requested.to_numpy()
        # Missing features are explicit categories. All temporal labels occur after the feature cutoff.
        stat=fitted(tr,y,f);population=np.full(len(y),y[tr].mean());base=keys[keys.reverse==0].set_index('promptkey')['index'];rev=keys[keys.reverse==1].set_index('promptkey')['index'];ix=df.promptkey.map(base).to_numpy();rx=df.promptkey.map(rev).to_numpy()
        Q=expit(L[:,0]-L[:,1]);praw=Q[ix];porder=(Q[ix]+1-Q[rx])/2
        def calibrate(prob):
            z=np.log(np.clip(prob,1e-6,1-1e-6)/np.clip(1-prob,1e-6,1))[:,None]
            return LogisticRegression(C=4).fit(z[ca],y[ca]).predict_proba(z)[:,1]
        qw=calibrate(porder);weight=min([0,.25,.5,.75,1],key=lambda w:np.mean(((1-w)*stat[ca]+w*qw[ca]-y[ca])**2))
        P={'population':population,'matched_logistic':stat,'qwen_raw_AB':praw,'qwen_raw_BA':1-Q[rx],'qwen_order_avg':porder,'qwen_platt':qw,'qwen_stat_mix':(1-weight)*stat+weight*qw}
        if domain=='public_retest':
            prior=(df.prev==1).astype(float).to_numpy();P['repeat_previous']=prior
        else:
            f2=np.column_stack([f,df.reported/400,df.kwh_requested/25,df.start_date_time.dt.hour/12,df.start_date_time.dt.weekday/4]);P['numeric_rich_logistic']=fitted(tr,y,f2)
        # Curriculum priorities use training responses only. Public-survey value means question balance;
        # EV value is the metered request available at decision time, not a causal energy estimate.
        for seed in [17,43,97]:
            tally=[]
            for kind in ['random','error','value']:
                pk,nt,ans=calc_head(H,L,out.tokens.to_numpy(),ix,y,tr,value,(praw-y)**2,kind,seed,domain);tally.append(nt)
                vals=P.setdefault('output_LoRA_'+kind,[]);vals.append(pk[ix])
                fits.append([domain,kind,seed,nt,ans,float(np.mean((pk[ix][te]-y[te])**2))])
            assert len(set(tally))==1
        for k in list(P):
            if isinstance(P[k],list):P[k]=np.mean(P[k],axis=0)
        for name,v in P.items():
            p=np.clip(v[te],1e-7,1-1e-7);yt=y[te];e=(p-yt)**2
            frames.append([domain,name,len(yt),g[te].nunique(),np.mean((p>=.5)==yt),e.mean(),-np.mean(yt*np.log(p)+(1-yt)*np.log1p(-p)),p.mean(),yt.mean()])
            deltas.append([domain,name,'matched_logistic',*ratio_ci((stat[te]-yt)**2-e,g[te])])
        alternatives=['matched_logistic','repeat_previous' if domain=='public_retest' else 'numeric_rich_logistic']
        for label in ['qwen_stat_mix','qwen_platt','output_LoRA_random','output_LoRA_error','output_LoRA_value','matched_logistic']:
            for refname in alternatives:
                lhs=(P[refname][te]-y[te])**2;rhs=(P[label][te]-y[te])**2
                strong_rows.append([domain,label,refname,*ratio_ci(lhs-rhs,g[te]),100*(lhs-rhs).mean()/lhs.mean()])
        for r in [0,.25,.5,.75,1]:
            hv=np.array([hashnum('availability|'+str(k))%10000/10000 for k in df.index])
            for mode in ['uniform_mask','correlated_history_mask']:
                if mode=='uniform_mask':avail=hv<r
                else:
                    ranks=np.argsort(np.argsort(.6*(1-stat)+.4*hv,kind='stable'),kind='stable')/len(y);avail=ranks<r
                pred=np.where(avail,qw,stat);router.append([domain,mode,r,avail[te].mean(),((pred[te]-y[te])**2).mean(),weight])
        duration.append([domain,len(df),tr.sum(),ca.sum(),te.sum(),int(g[te].nunique()),weight,len(np.unique(ix[te]))])
    for f,rows,cols in [('human_metrics',frames,'domain model n clusters accuracy brier logloss pred_rate true_rate'),('human_paired',deltas,'domain model baseline brier_gain lo hi'),('human_training',fits,'domain curriculum seed nonpadding_tokens_with_prompt answer_tokens test_brier'),('availability',router,'domain mask expected observed brier mix_weight'),('human_splits',duration,'domain n train cal test test_clusters mix_weight distinct_test_prompts')]:
        pd.DataFrame(rows,columns=cols.split()).to_csv(ROOT/'results'/(f+'.csv'),index=False)
    pd.DataFrame(strong_rows,columns='domain candidate comparator brier_gain lo hi relative_pct'.split()).to_csv(ROOT/'results/human_strong_contrasts.csv',index=False)
    out[['index','tokens','wall_s','dim']].to_csv(ROOT/'results/qwen_timing.csv',index=False)
if __name__=='__main__':run()
