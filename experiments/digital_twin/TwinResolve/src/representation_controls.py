"""Repeat the frozen base fits, inspect three state probes and 64 matched one-dimensional controls."""
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from neural import Model, SEEDS, hidden, states


def audit():
    tr, td = states(4096, 610)
    dev, _ = states(768, 611)
    test, donor = states(1024, 612, True)
    x = torch.cat([tr[0],td[0]])
    y = torch.cat([tr[1],td[1]])
    labels = np.vstack([tr[2],td[2]])
    probe_rows, control_rows = [], []
    for seed in SEEDS:
        torch.manual_seed(seed)
        net = Model(5,48,4,2,3)
        opt = torch.optim.AdamW(net.parameters(),lr=.001)
        rng = np.random.default_rng(seed)
        for _ in range(225):
            k=rng.integers(len(x),size=80)
            loss=(net(x[k])[:,0]-y[k]).abs().mean()
            opt.zero_grad();loss.backward();opt.step()
        pred, act=hidden(net,test[0])
        _, don=hidden(net,donor[0])
        _, train=hidden(net,x)
        _, val=hidden(net,dev[0])
        torch.save(net.state_dict(),f'cache/representation_base_{seed}.pt')
        for col,label in enumerate(['taper_active','vehicle_limited','vehicle_cap_A']):
            def fit(xx,t):
                return (LogisticRegression(max_iter=500,C=.4) if col<2 else Ridge(alpha=8)).fit(xx,t)
            def score(model,xx,target):
                if col<2:return roc_auc_score(target,model.predict_proba(xx)[:,1])
                return np.mean(np.abs(model.predict(xx)-target))*32
            fits=[fit(layer,labels[:,col]) for layer in train]
            dv=[score(model,xx,dev[2][:,col]) for model,xx in zip(fits,val)]
            level=int((np.argmax if col<2 else np.argmin)(dv)); m=fits[level]
            base=fit(x[:,-1].numpy(),labels[:,col])
            perm=fit(train[level],np.random.default_rng(109+seed+col).permutation(labels[:,col]))
            probe_rows.append([seed,label,'AUC' if col<2 else 'MAE_A',level,
                               score(m,act[level],test[2][:,col]), score(base,test[0][:,-1],test[2][:,col]),
                               score(perm,act[level],test[2][:,col])])
            if col!=0:continue
            direction=m.coef_.ravel()
            which=np.abs((donor[1]-test[1]).numpy()*32)>.5
            truth=((donor[1]-test[1]).numpy()*32)[which]
            rr=np.random.default_rng(12991+seed)
            directions=[('target',0,direction),('identical',0,direction)]+[('random',i,rr.normal(size=len(direction))) for i in range(64)]
            for label2,i,v in directions:
                v=torch.tensor((v/np.linalg.norm(v))[:,None],dtype=torch.float32)
                z=act[level] if label2=='identical' else don[level]
                with torch.inference_mode():
                    output=net(test[0],inter=(level,z,v))[:,0]
                d=((output-pred[:,0])*32).numpy()[which]
                control_rows.append([seed,label2,i,len(d),np.abs(d-truth).mean(),
                                     np.mean((np.sign(d)==np.sign(truth))&(np.abs(d)>.05)),np.median(np.abs(d))])
    pd.DataFrame(probe_rows,columns=['seed','state','metric','layer','hidden','visible_input','permuted']).to_csv('results/multistate_probes.csv',index=False)
    pd.DataFrame(control_rows,columns=['seed','direction','replicate','changed_pairs','change_mae_A','signed_effect_above_0_05A','median_abs_change_A']).to_csv('results/intervention_controls.csv',index=False)


if __name__=='__main__':
    with threadpool_limits(limits=3):audit()
