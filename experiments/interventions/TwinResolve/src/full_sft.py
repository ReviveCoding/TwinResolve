"""Exact full-vocabulary output-projection LoRA using frozen Qwen3-4B final hidden states."""
import json
import numpy as np
import pandas as pd
from scipy.special import expit,logsumexp
from setup_kernel import ROOT
from score import ci
from tool_tasks import R,pass_program
from observations import ratio_ci
from head_source import export

def batches(ids,y,tr,tokens,risk,errors,kind,seed):
    units=np.flatnonzero(tr);rng=np.random.default_rng(seed+1257);sampler=np.random.default_rng(seed+481)
    priority=units
    if kind!='random':
        vals=errors if kind=='error' else risk
        priority=units[np.argsort(-vals[units],kind='stable')[:len(units)//2]]
    lengths=tokens[ids]+1
    buckets={n:units[lengths[units]==n] for n in np.unique(lengths[units])}
    picked={n:np.intersect1d(v,priority) for n,v in buckets.items()}
    sizes=np.array(sorted(buckets));good=np.zeros(4097,bool);good[0]=True
    for n in range(1,len(good)):
        feasible=sizes[sizes<=n]
        if len(feasible):good[n]=good[n-feasible].any()
    assert good[-1]
    for _ in range(128):
        remaining=4096;rows=[]
        while remaining:
            ls=sizes[sizes<=remaining];n=int(sampler.choice(ls[good[remaining-ls]]));pool=picked[n] if len(picked[n]) else buckets[n]
            rows.append(rng.choice(pool));remaining-=n
        rows=np.asarray(rows);assert lengths[rows].sum()==4096
        yield rows

def adam(param,m,v,g,step,lr=.0009):
    m*=.9;m+=.1*g;v*=.999;v+=.001*(g*g)
    param-=lr*np.sqrt(1-.999**step)/(1-.9**step)*m/(np.sqrt(v)+1e-8)

def fit(H,Z,ids,y,curriculum,seed,schedule):
    rng=np.random.default_rng(seed);hs,vocab=H.shape[1],Z.shape[1]
    A=rng.normal(0,.006,(hs,16)).astype('f');B=np.zeros((16,vocab),'f');ma=np.zeros_like(A);va=ma.copy();mb=np.zeros_like(B);vb=mb.copy();answers=0
    for step,rows in enumerate(schedule,1):
        u,lookup=np.unique(ids[rows],return_inverse=True);n=len(rows);answers+=n
        h=H[u];project=h@A
        logits=Z[u]+project@B
        logits-=logits.max(axis=1,keepdims=True)
        np.exp(logits,out=logits);logits/=logits.sum(axis=1,keepdims=True)
        counts=np.bincount(lookup,minlength=len(u))
        logits*=counts[:,None]/n
        np.add.at(logits,(lookup,np.where(y[rows]==1,32,33)),-1/n)
        da=h.T@(logits@B.T)
        db=project.T@logits
        adam(A,ma,va,da,step);adam(B,mb,vb,db,step)
    assert step==128
    diff=Z[:,32]-Z[:,33]+(H@A)@(B[:,32]-B[:,33]);prediction=expit(diff)
    # Nonzero singular values of A @ B via two compact QR factors.
    ra=np.linalg.qr(A,mode='r');rb=np.linalg.qr(B.T,mode='r');s=np.linalg.svd(ra@rb.T,compute_uv=False)
    rank=int((s>s[0]*1e-4).sum())
    np.savez_compressed(ROOT/'cache/tool_tasks'/f'full_sft_{curriculum}_{seed}.npz',A=A,B_letters=B[:,[32,33]],singular_values=s)
    return prediction,answers,rank

def main():
    df=pd.read_csv(R/'fixtures.csv');n=int(df['index'].max())+1;o=pd.read_csv(R/'qwen_forward.csv').iloc[:n];assert len(o)==n;H=np.fromfile(R/'qwen_hidden.bin','f',count=n*2560).reshape(n,2560)
    zpath=R/'head_logits_151936.f32'
    Z=(np.memmap(zpath,dtype='f',mode='r',shape=(n,151936)) if zpath.exists() and zpath.stat().st_size==4*n*151936 else export(R,limit=n))
    x=np.asarray(Z).copy();x[:,32:34]=-np.inf;other=logsumexp(x,axis=1);del x
    err=float(np.max(abs(other-o.logsumexp_others)));assert err<.002,err
    ids=df['index'].to_numpy();y=df.y.to_numpy();tr=(df.cut=='train').to_numpy();ca=(df.cut=='cal').to_numpy();te=(df.cut=='test').to_numpy();p=expit(Z[:,32]-Z[:,33])[ids];risk=np.array([{'budget':3,'observe':1,'apply':3,'audit':2}[k] for k in df.kind])
    metrics=[];group=[];P={};saved=[]
    for k in ['random','error','value']:
        effects=[]
        for seed in [17,43,97]:
            yhat,na,r=fit(H,Z,ids,y,k,seed,batches(ids,y,tr,o.tokens.to_numpy(),risk,(p-y)**2,k,seed));u=yhat[ids]
            v=np.array([pass_program(z.kind,z.budget,z.view,z.act,z.option_A if w>=.5 else z.option_B) for z,w in zip(df.itertuples(),u)]);assert np.array_equal(v,(u>=.5)==y)
            effects.append(v.astype(float));saved.append(u);metrics.append([k,seed,524288,na,r,v[ca].mean(),v[te].mean(),np.mean((u[te]-y[te])**2)])
            for name in ['all','budget','observe','apply','audit']:
                mask=te if name=='all' else te&(df.kind==name).to_numpy()
                group.append([k,seed,name,mask.sum(),v[mask].sum(),v[mask].mean()])
            print(k,seed,round(v[te].mean(),4),'rank',r,flush=True)
        P[k]=np.stack(effects).mean(0)
    np.savez_compressed(ROOT/'inputs/tool_full_sft_predictions.npz',probs=saved)
    ctrl=max(['random','error'],key=lambda k:P[k][ca].mean());diff=(P['value']-P[ctrl])[te]
    raw_frozen=(p>=.5)==y
    paired=[]
    for k in P:
        for nm,control in [('frozen',raw_frozen),(ctrl,P[ctrl])]:
            delta=(P[k]-control)[te];paired.append([k,nm,*ratio_ci(delta,ids[te]),len(np.unique(ids[te]))])
    pd.DataFrame(metrics,columns='curriculum seed trained_tokens answer_tokens numerical_rank cal_pass test_pass test_Brier'.split()).to_csv(ROOT/'results/full_sft.csv',index=False)
    pd.DataFrame(group,columns='curriculum seed kind tasks passed rate'.split()).to_csv(ROOT/'results/full_sft_classes.csv',index=False)
    pd.DataFrame(paired,columns='curriculum control pass_gain lo hi unique_prompts'.split()).to_csv(ROOT/'results/full_sft_paired.csv',index=False)
    (ROOT/'results/full_sft_audit.json').write_text(json.dumps(dict(trainable_projection='complete native output vocabulary, rank 16',vocabulary=151936,other_logsumexp_max_error=err,parameters=16*(2560+151936),strong_control_locked_on_dev=ctrl,paired_gain_test_tasks=ci(diff).tolist(),primary_resampling='heldout prompt template, 4000 clustered bootstrap',unique_languages=1),indent=2))
if __name__=='__main__':main()
