from pathlib import Path
import json,copy,warnings
import numpy as np
import torch
from torch import nn
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'replayed'
D.mkdir(exist_ok=True)
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
R=np.load(ROOT/'data'/'archive_steps.npz')
period,trace,week=R['period'],R['trace'],R['week']
train,dev,test=[period==p for p in sorted(set(period))]
x=R['static'].astype('float32');y=R['y'].astype('float32')
xx=R['seq'].astype('float32');zz=R['exposure'].astype('float32')
rawx=x.copy(); xx=np.concatenate([xx,np.ones((*xx.shape[:2],1),dtype='float32')],axis=2)
wall=xx/np.array([32.,32.,8.,1.],dtype='float32')
exp=zz/np.array([32.,32.,8.,1.],dtype='float32')
tin=np.flatnonzero(train);di=np.flatnonzero(dev);tei=np.flatnonzero(test)
def group_w(i):
 t=trace[i];u,inv,ct=np.unique(t,return_inverse=True,return_counts=True);v=1/ct[inv];return (v/v.mean()).astype('float32')
def errors(pred,mask):
 ix=np.flatnonzero(mask)
 return float(np.average(np.abs(pred[ix]-y[ix]).mean(-1),weights=group_w(ix)))
def phys():
 old,new=x[:,0],x[:,1];previous=x[:,3]
 targets=np.where((new>old)&(old-previous>np.maximum(1.5,.1*old)),previous,previous+new-old)
 targets=np.minimum(new,np.maximum(0,targets))
 result=np.zeros_like(y);w=group_w(tin);coef={}
 for rising in (False,True):
  mask=(new>old)==rising
  for j in range(3):
   b,p=previous[tin],targets[tin];v=y[tin,j];sub=mask[tin]
   grid=np.linspace(0,1,101)
   err=[np.average(abs(b[sub]+f*(p[sub]-b[sub])-v[sub]),weights=w[sub]) for f in grid]
   weight=grid[np.argmin(err)];result[mask,j]=previous[mask]+weight*(targets[mask]-previous[mask]);coef[str((rising,j))]=weight
 return result,coef
prior,co=phys();persist=np.broadcast_to(x[:,3,None],y.shape).copy()
feat=np.c_[x,prior];mean=feat[train].mean(0);std=np.maximum(.1,feat[train].std(0));feat=np.clip((feat-mean)/std,-8,8).astype('float32')
models={'persistence':persist,'physical':prior}
flat=np.column_stack([feat,wall.reshape(len(x),-1),exp.reshape(len(x),-1)])
for label,anchor in [('trees',np.zeros_like(prior)),('trees_residual',prior)]:
 preds=[]
 for j in range(3):
  m=HistGradientBoostingRegressor(loss='squared_error',max_iter=75,max_leaf_nodes=7,min_samples_leaf=12,learning_rate=.055,l2_regularization=3,random_state=41,early_stopping=False).fit(flat[train],(y-anchor)[train,j],sample_weight=group_w(tin))
  preds.append(m.predict(flat)+anchor[:,j])
 models[label]=np.array(preds).T.clip(0,80)
W,E,F,Y,P,PREV=[torch.from_numpy(np.ascontiguousarray(z,dtype='float32')) for z in (wall,exp,feat,y/8.,prior/8.,persist/8.)]
class Model(nn.Module):
 def __init__(self,kind):
  super().__init__();self.kind=kind;self.flat=kind.startswith('mlp')
  self.axis=2 if self.flat or kind.startswith('dual') else 1
  self.direction=kind.endswith('abc')
  if self.flat:
   self.enc=nn.Sequential(nn.Linear(48,16),nn.Tanh())
  else:
   self.enc=nn.LSTM(4,12,batch_first=True)
  size=(16 if self.flat else 12)*self.axis+F.shape[1]
  self.head=nn.Sequential(nn.Linear(size,20),nn.Tanh(),nn.Linear(20,6 if self.direction else 3))
  nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
 def encode(self,s):
  if self.flat:return self.enc(s.flatten(1))
  return self.enc(s)[1][0][-1]
 def forward(self,i):
  h=[self.encode(W[i])]
  if self.axis==2:h+=[self.encode(E[i])]
  out=self.head(torch.cat([*h,F[i]],1))
  if self.direction:
   up,down=(nn.functional.softplus(out-3.)).chunk(2,1)
   return P[i]+up-down,up,down
  anchor=P[i] if self.kind.endswith('resid') else PREV[i]
  return anchor+out,None,None
def fit(kind,seed):
 torch.manual_seed(seed);m=Model(kind);opt=torch.optim.AdamW(m.parameters(),lr=.004,weight_decay=.002)
 rg=np.random.default_rng(seed);wt=torch.as_tensor(group_w(tin))
 best=float('inf');saved=None;best_ep=0
 for epoch in range(121):
  if epoch:
   m.train()
   for ids in np.array_split(rg.permutation(len(tin)),4):
    ix=tin[ids];hat,up,down=m(ix)
    loss=nn.functional.smooth_l1_loss(hat,Y[ix],beta=.15,reduction='none')
    if up is not None:
     d=Y[ix]-P[ix]
     loss+=.35*(nn.functional.smooth_l1_loss(up,d.clamp(min=0),beta=.15,reduction='none')+nn.functional.smooth_l1_loss(down,(-d).clamp(min=0),beta=.15,reduction='none'))
    opt.zero_grad();(loss.mean(-1)*wt[ids]).mean().backward();nn.utils.clip_grad_norm_(m.parameters(),2.);opt.step()
  m.eval()
  with torch.no_grad():
   yp=m(di)[0].clamp(0,10).numpy()*8.;val=np.average(np.abs(yp-y[di]).mean(-1),weights=group_w(di))
  if val<best-1.e-6:
   saved=copy.deepcopy(m.state_dict());best=float(val);best_ep=epoch
  elif epoch-best_ep>=23:break
 m.load_state_dict(saved);m.eval()
 with torch.no_grad():pred=m(np.arange(len(y)))[0].clamp(0,10).numpy()*8.
 return pred,best_ep
def metrics(pred,mask):
 i=np.flatnonzero(mask);ids,rev=np.unique(trace[i],return_inverse=True);abs_err=abs(pred[i]-y[i])
 es=np.stack([abs_err[rev==j].mean(0) for j in range(len(ids))])
 weeks=[week[i][np.flatnonzero(rev==j)[0]] for j in range(len(ids))]
 return es,np.array(weeks)
def cis(a,ws):
 u,ix=np.unique(ws,return_inverse=True);n=len(u)
 if n<2:return [a.mean()]*3
 count=np.bincount(ix);tot=np.bincount(ix,weights=a)
 W=np.random.default_rng(93482).multinomial(n,[1/n]*n,10000)
 v=(W@tot)/(W@count);return [float(a.mean()),*np.quantile(v,[.025,.975]).tolist()]
def main():
 epochs={}
 for kind in ['mlp_direct','mlp_resid','lstm_direct','dual_direct','dual_resid','dual_abc']:
  fits=[fit(kind,s) for s in (17,43,97)];models[kind]=np.mean([v[0] for v in fits],axis=0);epochs[kind]=[v[1] for v in fits]
  print(kind,'done',flush=True)
 champion=min(models,key=lambda k:errors(models[k],dev))
 simple=min(['persistence','physical','trees','trees_residual'],key=lambda k:errors(models[k],dev))
 neural=min(['lstm_direct','dual_direct','dual_resid','dual_abc'],key=lambda k:errors(models[k],dev))
 out={'physical_coefs':co,'seeds':[17,43,97],'epochs':epochs,'dev_winner':champion,'simple':simple,'neural':neural,'metrics':{}}
 ref,ws=metrics(models[simple],test)
 for key,v in models.items():
  err,ws=metrics(v,test)
  out['metrics'][key]={'dev':errors(v,dev),'test_macro':cis(err.mean(1),ws),'horizons':err.mean(0).tolist(),'paired_gain_vs_simple':cis((ref-err).mean(1),ws)}
 preds=np.stack([v for v in models.values()]);np.savez_compressed(D/'factual_predictions.npz',names=np.array(list(models)),pred=preds)
 (D/'neural.json').write_text(json.dumps(out,indent=2,default=float))
 print(champion,simple,neural,flush=True)
if __name__=='__main__':
 with threadpool_limits(limits=1):main()
