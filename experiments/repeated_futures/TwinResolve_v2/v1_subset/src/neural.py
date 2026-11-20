"""Fixed-budget CPU Transformer backtests and controlled representation interventions."""
import argparse
import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.linalg import orth
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score, log_loss
from threadpoolctl import threadpool_limits
torch.set_num_threads(3)
torch.set_num_interop_threads(1)
SEEDS=(17,43,97)

class Model(nn.Module):
    def __init__(self,nf,width,heads,depth,out):
        super().__init__()
        self.embed=nn.Linear(nf,width)
        self.pos=nn.Parameter(torch.zeros(1,16,width))
        self.layers=nn.ModuleList([nn.TransformerEncoderLayer(width,heads,width*2,dropout=0,batch_first=True,activation='gelu') for _ in range(depth)])
        self.head=nn.Linear(width,out)
    def forward(self,x,inter=None,activ=False):
        z=self.embed(x)+self.pos[:,:x.shape[1]]
        acts=[]
        for k,l in enumerate(self.layers):
            z=l(z)
            if inter is not None and k==inter[0]:
                _,donor,basis=inter
                delta=((donor-z[:,-1])@basis)@basis.T
                z=torch.cat([z[:,:-1],(z[:,-1]+delta).unsqueeze(1)],1)
            if activ:acts.append(z[:,-1])
        y=self.head(z[:,-1])
        return (y,acts) if activ else y

def tokens(df,features,idx,length):
    vals=df[features].to_numpy(float)
    mu=np.nanmean(vals[idx],0);sd=np.nanstd(vals[idx],0);sd[~np.isfinite(sd)|(sd<1e-6)]=1;mu[~np.isfinite(mu)]=0
    x=np.clip((vals-mu)/sd,-7,7)
    x=np.column_stack([np.nan_to_num(x),~np.isfinite(vals)])
    sid=df.sid.to_numpy();pieces=[]
    for lag in range(length-1,-1,-1):
        pos=np.arange(len(sid))-lag;keep=(pos>=0)&(sid[np.maximum(pos,0)]==sid)
        v=x[np.maximum(pos,0)].copy();v[~keep]=0
        pieces.append(np.column_stack([v,keep]))
    return torch.tensor(np.stack(pieces,axis=1),dtype=torch.float32)

def predict(m,x):
    m.eval()
    with torch.inference_mode():
        return torch.cat([m(t) for t in x.split(512)]).numpy()

def fit_real(task):
    b=pd.read_pickle('cache/'+('behavior' if task=='behavior' else 'sensor')+'.pkl')
    tr=np.flatnonzero(b.split.eq('train'));ca=np.flatnonzero(b.split.eq('cal'))
    feat=['sin','cos','dow','elapsed','history','prior_minutes','prior_kwh','declared_remaining','declared_kwh'] if task=='behavior' else ['pilot','lag1','lag2','oldpilot','elapsed','prior_kwh']
    x=tokens(b,feat,tr,4)
    y=torch.tensor(b['y' if task=='behavior' else 'target'].to_numpy(),dtype=torch.float32)
    quant=torch.tensor([.1,.5,.9]); rows=[]
    for seed in SEEDS:
        start=time.perf_counter();torch.manual_seed(seed);rng=np.random.default_rng(seed)
        if task=='behavior':model=Model(x.shape[-1],128,4,4,1);steps=240;batch=96
        else:model=Model(x.shape[-1],48,4,2,3);steps=320;batch=128
        optim=torch.optim.AdamW(model.parameters(),lr=.001)
        for _ in range(steps):
            sel=rng.choice(tr,batch);out=model(x[sel])
            if task=='behavior':loss=nn.functional.binary_cross_entropy_with_logits(out[:,0],y[sel])
            else:
                # Quantile residuals around available prior current, in amperes.
                last=torch.from_numpy(b.lag1.to_numpy()[sel].astype('float32'))
                err=y[sel,None]-(out+last[:,None]);loss=torch.maximum(quant*err,(quant-1)*err).mean()
            optim.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);optim.step()
        raw=predict(model,x)
        if task=='behavior':
            cal=LogisticRegression(C=50).fit(raw[ca],y[ca]);pred=cal.predict_proba(raw)[:,1]
            evals={'caltech_all':b.split.eq('test'),'known':b.split.eq('test')&b.cohort.eq('known'),'new_first':b.split.eq('test')&b.cohort.eq('new_first'),'anonymous':b.split.eq('test')&b.cohort.eq('anonymous'),'jpl':b.split.eq('external')}
            for group,mask in evals.items():
                if mask.any():
                    yy=y[mask.to_numpy()].numpy();q=pred[mask];rows.append([seed,group,mask.sum(),b.loc[mask,'sid'].nunique(),np.mean((q-yy)**2),log_loss(yy,q,labels=[0,1]),np.nan,np.nan])
        else:
            tri=np.sort(raw+b.lag1.to_numpy()[:,None],axis=1);ys=y.numpy()
            adjust=max(0,np.quantile(np.maximum(tri[ca,0]-ys[ca],ys[ca]-tri[ca,2]),.8))
            cap=b.pilot.to_numpy();pc=np.clip(tri[:,1],0,cap);lo=np.clip(tri[:,0]-adjust,0,cap);hi=np.clip(tri[:,2]+adjust,0,cap)
            for group,mask in {'caltech':b.split.eq('test'),'jpl':b.split.eq('external')}.items():
                if mask.any():
                    err=np.abs(pc[mask]-ys[mask]);g=pd.DataFrame({'err':err,'sid':b.loc[mask,'sid']})
                    rows.append([seed,group,mask.sum(),g.sid.nunique(),err.mean(),g.groupby('sid').err.mean().mean(),np.mean((ys[mask]>=lo[mask])&(ys[mask]<=hi[mask])),(hi[mask]-lo[mask]).mean()])
        torch.save(model.state_dict(),f'cache/{task}_transformer_{seed}.pt')
        print(task,seed,round(time.perf_counter()-start,1),flush=True)
    cols=['seed','group','n','sessions']+(['brier','binary_nll','unused1','unused2'] if task=='behavior' else ['mae_A','session_macro_mae_A','coverage80','width_A'])
    pd.DataFrame(rows,columns=cols).to_csv(f'results/transformer_{task}.csv',index=False)

def states(n,seed,held=False):
    r=np.random.default_rng(seed);L=10
    pilot=r.choice([8.,16.,24.,32.],(n,4));pilot=np.repeat(pilot,3,axis=1)[:,:L]
    t=np.arange(L)[None,:];soc0=r.uniform(.35,.92,(n,1));speed=r.uniform(.006,.018,(n,1))
    soc=np.minimum(.995,soc0+t*speed);cap=r.uniform(21,33,(n,1))
    taper=r.uniform(.68,.85,(n,1))
    # Donor differs in one physical mechanism only. Identical pilot, sensor noise and initial state.
    noise=r.normal(0,.2,(n,L))
    def world(late):
        th=np.clip(taper+late,.60,.94);curve=(np.maximum(0,1-soc)/(1-th))
        if held: curve=curve**1.45
        accept=cap*np.minimum(1,curve)
        actual=np.minimum(pilot,accept)
        sensor=np.clip(actual+noise,0,35)
        previous=np.pad(sensor[:,:-1],((0,0),(1,0)),mode='edge')
        # No hidden SoC, cap or taper enters the predictor.
        voltage=np.broadcast_to((208+speed*100)/220,(n,L))
        x=np.stack([pilot/32,previous/32,np.cumsum(previous,axis=1)/320,np.broadcast_to(t/(L-1),(n,L)),voltage],axis=2)
        labels=np.column_stack([(soc[:,-1]>th[:,0]),(pilot[:,-1]>=accept[:,-1]),cap[:,0]/32])
        return torch.tensor(x,dtype=torch.float32),torch.tensor(actual[:,-1]/32,dtype=torch.float32),labels
    return world(0),world(-.12)

def hidden(m,x):
    m.eval();outs=[];per=[[] for _ in m.layers]
    with torch.inference_mode():
        for z in x.split(512):
            v,f=m(z,activ=True);outs.append(v);[col.append(feat) for col,feat in zip(per,f)]
    return torch.cat(outs),[torch.cat(col) for col in per]

def representation():
    tr,td=states(4096,610);dev,dd=states(768,611);test,don=states(1024,612,True)
    x=torch.cat([tr[0],td[0]]);y=torch.cat([tr[1],td[1]]);state=torch.tensor(np.vstack([tr[2],td[2]])[:,:2],dtype=torch.float32)
    metrics=[];effects=[]
    for seed in SEEDS:
        for mode in ('base','monotonic','auxiliary','both'):
            torch.manual_seed(seed);m=Model(5,48,4,2,3);opt=torch.optim.AdamW(m.parameters(),lr=.001)
            rng=np.random.default_rng(seed)
            for step in range(225):
                idx=rng.integers(len(x),size=80);xx=x[idx];z=m(xx); loss=(z[:,0]-y[idx]).abs().mean()
                if mode in ('monotonic','both'):
                    higher=xx.clone();higher[:,-1,0]=torch.clamp(higher[:,-1,0]+.125,max=1)
                    loss=loss+.35*torch.relu(z[:,0]-m(higher)[:,0]).mean()
                if mode in ('auxiliary','both'):loss=loss+.12*nn.functional.binary_cross_entropy_with_logits(z[:,1:],state[idx])
                opt.zero_grad();loss.backward();opt.step()
            p,acts=hidden(m,test[0]); pdon,dacts=hidden(m,don[0])
            error=((p[:,0]-test[1])*32).abs().numpy(); normal=test[2][:,0]==0
            metrics.append([seed,mode,error.mean(),(error>2).mean(),error[normal].mean(),error[~normal].mean()])
            if mode!='base':continue
            trainz,tra=hidden(m,x);devz,dva=hidden(m,dev[0]);scores=[]
            for layer in range(len(tra)):
                probe=LogisticRegression(max_iter=500,C=.4).fit(tra[layer],state[:,0])
                sc=roc_auc_score(dev[2][:,0],probe.predict_proba(dva[layer])[:,1])
                scores.append((sc,layer,probe))
            _,layer,probe=max(scores,key=lambda t:t[0]); direction=probe.coef_[0]
            dirs={'target':direction,'random':rng.normal(size=len(direction)),'same_state':direction}
            logitbase=LogisticRegression(max_iter=500).fit(x[:,-1].numpy(),state[:,0])
            perm=LogisticRegression(max_iter=500).fit(tra[layer],rng.permutation(state[:,0].numpy()))
            baseauc=roc_auc_score(test[2][:,0],logitbase.predict_proba(test[0][:,-1])[:,1])
            auc=roc_auc_score(test[2][:,0],probe.predict_proba(acts[layer])[:,1])
            aucnull=roc_auc_score(test[2][:,0],perm.predict_proba(acts[layer])[:,1])
            true=(don[1]-test[1]).numpy()*32;valid=np.abs(true)>.5
            for label,d in dirs.items():
                d=torch.tensor((d/np.linalg.norm(d))[:,None],dtype=torch.float32)
                dh=dacts[layer] if label!='same_state' else acts[layer]
                with torch.inference_mode(): out=m(test[0],inter=(layer,dh,d))[:,0]
                delta=((out-p[:,0])*32).numpy()
                effects.append([seed,layer,label,auc,baseauc,aucnull,valid.sum(),np.abs(delta[valid]-true[valid]).mean(),np.mean(np.sign(true[valid])==np.sign(delta[valid])),np.median(np.abs(delta[valid])),np.median(np.abs(true[valid]))])
            print('white-box',seed,'layer',layer,flush=True)
    pd.DataFrame(metrics,columns=['seed','training','mae_A','error_over_2A_rate','normal_mae','taper_mae']).to_csv('results/representation_training.csv',index=False)
    pd.DataFrame(effects,columns=['seed','layer','intervention','probe_auc','input_auc','permutation_auc','changed_pairs','change_mae_A','sign_accuracy','median_abs_patch_A','median_abs_truth_A']).to_csv('results/representation_patches.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=['behavior','physics','representation','all']);arg=p.parse_args()
    with threadpool_limits(limits=3):
        if arg.task=='all':
            for t in ('physics','behavior'):fit_real(t)
            representation()
        elif arg.task=='representation':representation()
        else:fit_real(arg.task)
