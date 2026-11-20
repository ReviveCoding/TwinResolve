"""Paired component fits. Future outcomes only enter supervised training and post-action evaluation."""
from run_config import *
from accept import Observer,restore,infer,LEVEL,features,torch
from torch import nn
from geometry import geom
from functools import lru_cache
import itertools,random,pandas as pd,time,pickle
MASKS=((np.arange(256)[:,None]>>np.arange(8))&1).astype('h')
SCALE=np.array([1,60,48,80,4,1,35,3,3,4,4,4,36,35,70,30,1,3,288,3],dtype='f')
def hist(s):
    p=s[:,:,16:28:2];v=s[:,:,17:28:2];return np.stack([p,np.maximum(v,0),(v>=0).astype('f'),np.ones_like(p)],axis=-1).reshape(-1,6,4)
def state_x(s,observer,tclock):
    flat=s.reshape(-1,8,32);hx=hist(flat)
    pr=infer(observer,hx).reshape(len(flat),8,8);cdf=pr.cumsum(-1);mean=pr@LEVEL
    lo=LEVEL[np.argmax(cdf>=.1,-1)];hi=LEVEL[np.argmax(cdf>=.9,-1)]
    raw=flat[:,:,[*range(16),28,29,30,31]].copy();ph=raw[:,:,5].astype('i');raw[:,:,5]=0
    if not tclock:raw[:,:,15]=0
    raw=np.clip(raw/SCALE,-5,5)
    return np.ascontiguousarray(np.concatenate([raw,pr,(mean/32)[...,None],((hi-lo)/32)[...,None]],axis=-1),'f'),ph
def control_targets(z):
    leaves=z['leaf'];raw=z['controls'][:,0,4:];n=z['n'].astype(int)
    valid=(np.arange(8)[None,:]<n[:,None]);loss=np.maximum(0,raw[:,None,None,:]-leaves[:,:,:,4:])*valid[:,None,None]
    tail=loss.max(-1);u=-leaves[:,:,:,0]-1.5*leaves[:,:,:,1]-.22*tail
    node=np.concatenate([u[:,:,0][:,None,:],u],axis=1)
    return 10*(node-node[:,:,[0]])
def common_arrays(s,d):
    s=s.reshape(-1,8,32);d=d.reshape(-1,4,8);label,cuts,b=geom(s,d)
    after=np.maximum(0,b[:,None,:]-d)-b[:,None,:]
    # Optimality labels after individual directional moves in an ordered exchange.
    direction=np.zeros((len(s),4,4),'f');who=np.full((len(s),4,4),8,'i');sign=np.zeros_like(who);cur=np.zeros_like(after,'h')
    for i in range(len(s)):
        for a in range(4):
            ids=list(np.flatnonzero(d[i,a]>0))+list(np.flatnonzero(d[i,a]<0));ids=ids[:4]
            for j,k in enumerate(ids):who[i,a,j]=k;sign[i,a,j]=d[i,a,k]
    old=np.repeat(label[:,[0]],4,axis=1)
    for j in range(4):
        for a in range(4):
            ids=who[:,a,j];active=ids<8;ii=np.flatnonzero(active);kk=ids[active]
            cur[ii,a,kk]=np.maximum(0,b[ii,kk]+cur[ii,a,kk]-sign[ii,a,j])-b[ii,kk]
            nh=(cuts+(cur[:,a]@MASKS.T)).max(-1);direction[:,a,j]=np.abs(old[:,a]-nh);old[:,a]=nh
    np.testing.assert_array_equal(old,label[:,17:21])
    return label,cuts,b,who,sign,direction
@lru_cache(maxsize=5)
def dataset(split):
    z=dict(np.load(DATA/(split+'_tree.npz')));s=z['s'].reshape(-1,8,32);d=z['d'].reshape(-1,4,8)
    lab,cuts,b,who,sign,direction=common_arrays(s,d)
    return z,s,d,lab,cuts,b,who,sign,direction
def observer_for(c,t,seed,variant):
    if variant in ['em','hmm']:return restore(variant,1,0,17,variant)
    if variant in ['tcn','gru_d']:return restore(variant,1,1,seed,f'{variant}_1_1_{seed}')
    return restore('filter',c,t,seed)
def inputs_for(s,d,b,who,sign,obs,clock):
    x,ph=state_x(s,obs,clock)
    return tuple(torch.from_numpy(a) for a in [x,ph.astype('int64'),b.astype('f'),d.astype('f'),who.astype('int64'),sign.astype('f')])
class Head(nn.Module):
    def __init__(self,graph,directional,variant='main'):
        super().__init__();self.graph=graph;self.direct=directional;self.variant=variant;H=16
        self.local=nn.Sequential(nn.Linear(30,H),nn.Tanh())
        self.mix=nn.Sequential(nn.Linear(H*3,H),nn.Tanh());self.denc=nn.Sequential(nn.Linear(H+1,H),nn.Tanh())
        self.total=nn.Sequential(nn.Linear(H,12),nn.Tanh(),nn.Linear(12,1))
        self.slope=nn.Sequential(nn.Linear(2*H,12),nn.Tanh(),nn.Linear(12,2))
        self.util=nn.Sequential(nn.Linear(3*H+4,24),nn.Tanh(),nn.Linear(24,1))
    def forward(self,x,ph,b,actions,who,sign):
        B=len(x);active=x[:,:,0:1];base=self.local(x)*active
        glob=base.sum(1,keepdim=True)/active.sum(1,keepdim=True).clamp_min(1)
        adj=(ph[:,:,None]==ph[:,None,:]).float()*active.transpose(1,2)
        near=adj@base/adj.sum(-1,keepdim=True).clamp_min(1)
        h=self.mix(torch.cat([base,glob.expand_as(base),near if self.graph else glob.expand_as(base)],-1))*active
        eye=torch.eye(8,device=x.device)[None,:,:];raw=b[:,None,:]
        after=(raw-actions).clamp_min(0);minus=(raw-eye).clamp_min(0);plus=raw+eye
        def embed(debt):
            n=debt.shape[1];v=self.denc(torch.cat([h[:,None].expand(-1,n,-1,-1),debt[...,None]/8],-1))*active[:,None]
            summed=v.sum(2);value=self.total(summed).squeeze(-1)
            return v,summed,value
        vals=torch.cat([raw,after,minus,plus],1)
        v,summed,H=embed(vals)
        h0=H[:,0];g_scalar=h0[:,None]-H[:,1:5]
        loc=v[:,0];q0=self.slope(torch.cat([loc,summed[:,[0]].expand_as(loc)],-1)).sigmoid()
        r0=q0[:,:,0];a0=q0[:,:,1]
        if self.variant=='tied':r0=a0=(r0+a0)/2
        predsteps=[];current=raw.expand(-1,4,-1).clone();ids_b=torch.arange(B)[:,None];ids_a=torch.arange(4)[None,:]
        for j in range(4):
            ids=who[:,:,j];idx=ids.clamp(max=7);sg=sign[:,:,j]
            if j==0 or self.variant=='frozen':
                vj=loc[ids_b,idx];gj=summed[:,[0]].expand(-1,4,-1)
            else:
                enc,gj,_=embed(current);vj=enc[ids_b,ids_a,idx]
            pro=self.slope(torch.cat([vj,gj],-1)).sigmoid()
            if self.variant=='tied':pro=pro.mean(-1,keepdim=True).expand_as(pro)
            pred=torch.where(sg>0,pro[:,:,0],pro[:,:,1])*(ids<8)
            predsteps.append(pred)
            move=torch.nn.functional.one_hot(idx,8)*sg[...,None]
            current=(current-move).clamp_min(0)
        steps=torch.stack(predsteps,dim=-1)
        g_dir=(steps*sign).sum(-1)
        recv=actions.clamp_min(0)@h;donor=(-actions).clamp_min(0)@h
        ctx=h.sum(1)[:,None].expand(-1,4,-1)
        extra=torch.stack([actions.abs().sum(-1),actions.sum(-1), (actions*x[:,:,7][:,None]).sum(-1),
                           (actions*x[:,:,9][:,None]).sum(-1)],-1)
        out=self.util(torch.cat([recv,donor,ctx,extra],-1)).squeeze(-1);out=out-out[:,[0]]
        geom=g_dir if self.direct else g_scalar
        if self.variant=='direct_g':geom=torch.zeros_like(geom)
        score=out+.12*geom
        return score,H,r0,a0,steps,g_dir,g_scalar
def elem(a,idx):return tuple(v[idx] for v in a)
def fit(ax,lab,step_target,util,seed,g,d,variant):
    torch.manual_seed(seed);m=Head(g,d,variant);opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.0003)
    generator=torch.Generator().manual_seed(seed)
    label=torch.tensor(lab);ysteps=torch.tensor(step_target);target=torch.tensor(util.reshape(-1,4),dtype=torch.float32)
    htrue=torch.cat([label[:,[0]],label[:,17:21],(label[:,[0]]-label[:,1:9]),label[:,[0]]+label[:,9:17]],1)
    weights=torch.tensor(np.tile([1,.25,.25,.25,.25],len(label)//5),dtype=torch.float32)
    valid=ax[0][:,:,0].sum(-1)>0
    ix=torch.where(valid)[0];l1=torch.nn.functional.smooth_l1_loss
    for epoch in range(CFG['action_epochs']):
        perm=ix[torch.randperm(len(ix),generator=generator)]
        for idx in perm.split(160):
            w=weights[idx];inp=elem(ax,idx);pred,H,R,A,steps,_,_=m(*inp);y=target[idx].clamp(-5,5);lab_=label[idx]
            loss=(l1(pred,y,reduction='none').mean(1)*w).mean()
            if variant!='norank':
                diff=y[:,:,None]-y[:,None,:];pdiff=pred[:,:,None]-pred[:,None,:];msk=diff.abs()>.05
                loss+=.07*(torch.nn.functional.softplus(-diff.sign()*pdiff)*msk*w[:,None,None]).mean()
            if d:
                active=inp[0][:,:,0]
                da=(R-lab_[:,1:9]).square()+(A-lab_[:,9:17]).square()
                loss+=.18*(da*active*w[:,None]).mean()
                mask=(inp[4]<8).float()
                loss+=.13*((steps-ysteps[idx]).square()*mask*w[:,None,None]).mean()
                if variant!='unordered':loss+=.035*((R-A).clamp_min(0)*active).mean()
            else:loss+=.16*(l1(H,htrue[idx],reduction='none')*w[:,None]).mean()
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),3);opt.step()
    return m.eval()
def predict(m,ax):
    out=[[] for _ in range(4)]
    with torch.no_grad():
        for idx in torch.arange(len(ax[0])).split(512):
            z=m(*elem(ax,idx))
            for j,sub in enumerate([z[0],z[2],z[3],z[5] if m.direct else z[6]]):out[j].append(sub.numpy())
    return tuple(np.concatenate(v) for v in out)
def rname(c,t,g,d,seed,variant):return f'{variant}_{c}{t}{g}{d}_{seed}'
def seed_run(seed):
    z,s,delta,lab,_,b,who,sign,steps=dataset('fit');y=control_targets(z)
    for c,t in itertools.product([0,1],repeat=2):
        for variant in (['main','em','hmm','tcn','gru_d','frozen','tied','direct_g','norank','unordered'] if c*t==1 else ['main']):
            observer=observer_for(c,t,seed,variant)
            ax=inputs_for(s,delta,b,who,sign,observer,t)
            for g,d in (itertools.product([0,1],repeat=2) if variant=='main' else [(int(variant!='tcn'),1)]):
                name=rname(c,t,g,d,seed,variant)
                if (W/(name+'.head')).exists():continue
                model=fit(ax,lab,steps,y,seed,g,d,variant)
                torch.save(model.state_dict(),W/(name+'.head'))
        print('complete fits',seed,c,t,flush=True)
if __name__=='__main__':seed_run(int(sys.argv[1]))
