"""Same battery pairs and intervention controls for an actual temporal Transformer."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
source,out=map(Path,sys.argv[1:]);sys.path.insert(0,str(source/'src'))
from patching import data
from common import interval
torch.set_num_threads(1);torch.set_num_interop_threads(1)
def tokens(x):
    z=np.zeros((len(x),9,4),dtype='float32')
    z[:,:,0]=x[:,:9];z[:,:8,1]=x[:,9:17];z[:,:8,2]=1;z[:,:,3]=np.cumsum(z[:,:,1],axis=1)/8
    return torch.tensor(z)
class Temporal(nn.Module):
    def __init__(self):
        super().__init__();self.embed=nn.Linear(4,24);self.pos=nn.Parameter(torch.zeros(1,9,24))
        self.att=nn.TransformerEncoderLayer(24,3,48,dropout=0,batch_first=True);self.head=nn.Linear(24,1)
        self.register_buffer('mask',torch.ones(9,9,dtype=torch.bool).triu(1))
    def states(self,x):return self.att(self.embed(x)+self.pos,src_mask=self.mask)[:,-1,:]
    def forward(self,x):return self.head(self.states(x)).flatten()
def hidden(model,z):
    with torch.no_grad():return torch.cat([model.states(t) for t in tokens(z).split(256)]).numpy().astype(float)
with threadpool_limits(limits=1):
    x,d,y,yd,lev,_=data(4096,920411,False);a,b,base,doy,_,_=data(1536,920412,True);truth=doy-base
    rd=Ridge(alpha=2).fit(np.c_[x,d,d-x],yd-y).predict(np.c_[a,b,b-a])
    xx=tokens(x);target=torch.tensor(y/32,dtype=torch.float32);errors={}
    for seed in (17,43,97):
        torch.manual_seed(seed);g=np.random.default_rng(seed);model=Temporal();opt=torch.optim.AdamW(model.parameters(),lr=.001)
        for i in range(420):
            ix=g.integers(0,len(x),96);loss=(model(xx[ix])-target[ix]).square().mean()
            opt.zero_grad();loss.backward();opt.step()
        model.eval();hx=hidden(model,x);train_diff=hidden(model,d)-hx;diff=hidden(model,b)-hidden(model,a)
        w=model.head.weight.detach().numpy().reshape(-1).astype(float)*32;pc=np.linalg.svd(train_diff,full_matrices=False)[2].T
        q=np.linalg.qr(np.random.default_rng(seed).normal(size=(24,24)))[0]
        phys=Ridge(alpha=3).fit(hx,lev).coef_;phys/=np.linalg.norm(phys);unit=w/np.linalg.norm(w)
        preds={'no_change':np.zeros_like(truth),'observable_ridge':rd,'full':diff@w,'physical_one':(diff@phys)*(phys@w),'readout_one':(diff@unit)*np.linalg.norm(w)}
        np.testing.assert_allclose(preds['full'],preds['readout_one'],atol=1e-10)
        for k in (1,2,4,8,16):
            for name,v in [('train_PC',pc),('random',q)]:
                V=v[:,:k];preds[f'{name}_{k}']=(diff@V)@(V.T@w)
        for name,z in preds.items():errors.setdefault(name,[]).append(abs(z-truth))
    rows=[];ridge_err=abs(rd-truth)
    for name,xerr in errors.items():
        e=np.mean(xerr,axis=0)
        for st,sel in [('all',np.ones(len(truth),bool)),('positive',truth>.05),('negative',truth<-.05),('null',abs(truth)<=.05),('large',abs(truth)>.5)]:
            rows.append((name,st,int(sel.sum()),e[sel].mean(),*interval((ridge_err-e)[sel])))
    pd.DataFrame(rows,columns='mechanism stratum pairs MAE gain_over_observable_ridge lo hi'.split()).to_csv(out/'mechanism_transformer.csv',index=False)
