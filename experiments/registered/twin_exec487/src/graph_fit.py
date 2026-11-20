"""Fit matched set, physical-graph and counterfactual-topology predictors on paired action outcomes."""
from pathlib import Path
import sys,copy,numpy as np,pandas as pd,torch
from torch import nn
R=Path(__file__).resolve().parents[1];D=R/'data';O=R/'results'
torch.set_num_threads(1);torch.set_num_interop_threads(1)
MODES=['set','graph','shuffle','noPhase','noFeeder','tcnSet']
class Net(nn.Module):
 def __init__(self,kind):
    super().__init__();self.kind=kind;self.l=nn.LSTM(3,4,batch_first=True);self.c=nn.Conv1d(3,4,2);self.node=nn.Linear(8,6);self.top=nn.Linear(24,8);self.out=nn.Linear(8,2)
 def forward(self,x):
    head=x[:,:,:8];seq=torch.stack([x[:,:,8:16:2],x[:,:,9:16:2],x[:,:,16:20]],dim=-1).reshape(-1,4,3)
    h=torch.tanh(self.c(seq.transpose(1,2))[:,:,-1]) if self.kind=='tcnSet' else self.l(seq)[1][0][-1]
    n=torch.tanh(self.node(torch.cat([h.reshape(-1,8,4),head[:,:,4:8]],-1)));active=head[:,:,0];phase=head[:,:,1].clone()
    if self.kind=='shuffle':
        # Rotate among active vertices only. The multiset of phase degrees is exactly preserved.
        ids=torch.arange(8,device=x.device).expand(len(x),-1);ordered=torch.sort(torch.where(active>0,ids,ids+8),1).values%8
        count=active.sum(1).long().clamp(min=1);k=(ids+1)%count[:,None];src=torch.gather(ordered,1,k)
        new=phase.clone();new.scatter_(1,ordered,torch.where(ids<count[:,None],torch.gather(phase,1,src),torch.gather(phase,1,ordered)));phase=new
    donor=(n*head[:,:,2:3]).sum(1);rec=(n*head[:,:,3:4]).sum(1);group=(phase*head[:,:,3]).sum(1,keepdim=True)
    phasepool=(n*(active*(phase==group)).unsqueeze(-1)).sum(1)/4;feed=(n*active.unsqueeze(-1)).sum(1)/8
    if self.kind in ('set','noPhase','tcnSet'):phasepool=phasepool*0.
    if self.kind=='noFeeder':feed=feed*0.
    a=torch.tanh(self.top(torch.cat([donor,rec,phasepool,feed],1)));return nn.functional.softplus(self.out(a)-2.)
def ds(s,r):
 g=np.load(D/f'graph_{s}_{r}.npz');c=np.load(D/f'candidate_{s}_{r}.npz');ix=g['idx'];return torch.tensor(g['nodes'].astype('f4')),torch.tensor(c['y'][ix,:2].astype('f4')),c['ids'][ix]
def flatten(m):
 L=m.l;v=[L.weight_ih_l0,L.weight_hh_l0,L.bias_ih_l0+L.bias_hh_l0,m.c.weight,m.c.bias,m.node.weight,m.node.bias,m.top.weight,m.top.bias,m.out.weight,m.out.bias]
 return np.concatenate([x.detach().numpy().ravel() for x in v])
def main():
 results=[]
 for r in [0,1]:
    x,y,id0=ds(0,r);v,t,iv=ds(2,r);par=[]
    # Final calibration state is independent of this fixed epoch protocol.
    for j,kind in enumerate(MODES):
      torch.manual_seed(17117);m=Net(kind);opt=torch.optim.AdamW(m.parameters(),lr=.004,weight_decay=.002);rg=np.random.default_rng(54017)
      for e in range(14):
        m.train()
        for ids in np.array_split(rg.permutation(len(x)),max(1,len(x)//384)):
            pr=m(x[ids]);loss=nn.functional.smooth_l1_loss(pr,y[ids],beta=.10)+.25*nn.functional.smooth_l1_loss(pr[:,0]-pr[:,1],y[ids,0]-y[ids,1],beta=.10);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.5);opt.step()
      m.eval()
      with torch.no_grad():pred=torch.cat([m(v[i:i+512]) for i in range(0,len(v),512)]).numpy()
      np.save(D/f'gnncheck_{r}_{j}.npy',pred[:96]);error=np.abs(pred-t.numpy()).mean(0);par.append(flatten(m))
      results.append(dict(regime=r,kind=kind,train_candidates=len(x),cal_candidates=len(v),benefit_mae=error[0],harm_mae=error[1],parameters=len(par[-1])))
      print(r,kind,len(x),error,flush=True)
    np.save(D/f'gnn_{r}.npy',np.stack(par));pd.DataFrame(results).to_csv(O/'graph_calibration.csv',index=False)
if __name__=='__main__':main()
