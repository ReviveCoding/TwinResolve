"""Charging-only counterpart of the multi-input pretraining study on archived ACN current."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from threadpoolctl import threadpool_limits

from neural import Model, SEEDS


def series():
    d = pd.read_pickle('cache/sensor.pkl').reset_index(drop=True)
    j = np.arange(6,len(d))
    elapsed = d.elapsed.to_numpy()
    sess = d.sid.to_numpy()
    # Only completely observed and contiguous six-window prefixes can be used.
    j = j[(sess[j]==sess[j-6]) & ((elapsed[j]-elapsed[j-6])==30)]
    values=np.column_stack([np.clip(d.target/32,0,3),np.clip(d.pilot/32,0,3),
                            np.clip(d.elapsed/720,0,2),np.zeros(len(d))]).astype('float32')
    data=torch.from_numpy(values[j[:,None]+np.arange(-6,0)[None,:]])
    return data,torch.from_numpy(values[j,:2]),d.iloc[j].reset_index(drop=True)


def audit():
    x,y,d=series()
    tr=np.flatnonzero(d.split.eq('train'))
    mask=d.split.eq('test').to_numpy()
    ev=np.flatnonzero(mask)
    rows=[]
    for seed in SEEDS:
        for arm in ('supervised_160','supervised_320','masked','next','both'):
            torch.manual_seed(seed);model=Model(x.shape[-1],48,4,2,2)
            opt=torch.optim.AdamW(model.parameters(),lr=.001)
            sr=np.random.default_rng(seed);pre=np.random.default_rng(seed+8000)
            npre=160 if arm in ('masked','next','both') else 0
            nsup=320 if arm=='supervised_320' else 160
            for step in range(npre+nsup):
                warm=step<npre
                idx=(pre if warm else sr).choice(tr,96)
                xx=x[idx].clone()
                if warm and arm in ('masked','both'):
                    loc=pre.integers(0,5,len(idx))
                    target=xx[np.arange(len(idx)),loc,:2].clone()
                    xx[np.arange(len(idx)),loc,:2]=0.;xx[np.arange(len(idx)),loc,3]=1.
                z=model.embed(xx)+model.pos[:,:xx.shape[1]]
                for layer in model.layers:z=layer(z)
                out=model.head(z)
                if not warm:loss=nn.functional.l1_loss(out[:,-1,0],y[idx,0])
                else:
                    if arm=='next':loss=nn.functional.l1_loss(out[:,-1],y[idx])
                    else:
                        loss=nn.functional.l1_loss(out[np.arange(len(idx)),loc],target)
                        if arm=='both':loss=.5*(loss+nn.functional.l1_loss(out[:,-1],y[idx]))
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
            model.eval()
            with torch.inference_mode():
                q=torch.cat([model(x[chunk])[:,0] for chunk in np.array_split(ev,max(1,len(ev)//512))])
            err=np.abs(np.clip(q.numpy()*32,0,80)-y[ev,0].numpy()*32)
            rows.append([seed,arm,npre,nsup,(npre+nsup)*96*6,len(ev),d.loc[mask,'sid'].nunique(),err.mean(),(err>2).mean()])
            print(seed,arm,round(float(err.mean()),4),flush=True)
    out=pd.DataFrame(rows,columns=['seed','training','pretrain_steps','supervised_steps','input_tokens','test_windows','test_sessions','mae_A','error_over_2A_rate'])
    out.to_csv('results/charging_pretraining.csv',index=False)


if __name__=='__main__':
    with threadpool_limits(limits=3):audit()
