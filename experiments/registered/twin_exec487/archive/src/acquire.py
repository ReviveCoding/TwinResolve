from pathlib import Path
import itertools,json
import numpy as np
from scipy.special import ndtr,xlogy
from pulse import response,trace
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'replayed'
D.mkdir(exist_ok=True)
WORLD=list(itertools.product(range(4),[8,10,12,16,20]))
S=len(WORLD)
SHAPES=['balanced','contrast','long','unequal']
def prob_bins(means,edges,sd):
    arr=ndtr((np.r_[-np.inf,edges,np.inf][None,:]-np.asarray(means)[:,None])/sd)
    return np.diff(arr,axis=1)
class Plant:
 def __init__(self,soft):
  self.q=[]
  self.grid_obs=np.array([8.75,10.5,12.5,14.5,16.5])
  self.grid_q=np.array([1.,3.,5.,7.,9.,12.,15.,20.,25.,30.])
  self.obs={};self.mu={};self.marg=np.zeros((3,S));self.q_mu=[]
  for k in [1,2,3,5]:
   for p in [8,16]:
    mu=np.array([response(np.full(k,p),l,c,soft)[-1] for l,c in WORLD])
    self.obs[k,p]=prob_bins(mu,self.grid_obs,1.0);self.mu[k,p]=mu
  for h in [1,2,3]:
   self.marg[h-1]=[response(np.full(h,16),l,c,soft).sum()-8*h for l,c in WORLD]
  for scheme in SHAPES:
   m=[]
   for rep in range(2):
    p=trace(2,'contrast' if scheme in ('contrast','unequal') else 'repeat' if scheme=='balanced' else 'long',1 if scheme=='unequal' else rep)
    m.append(np.array([response(p,l,c,soft).sum()-len(p)*8. for l,c in WORLD]))
   P1,P2=[prob_bins(mu,self.grid_q,2.0) for mu in m]
   self.q.append((P1[:,:,None]*P2[:,None,:]).reshape(S,-1));self.q_mu.append(m)
def eval_cases(N,seed,true,calc,lock=None):
 rg=np.random.default_rng(seed);nq=len(SHAPES);rows=np.arange(N);state=rg.integers(S,size=(2,N))
 weight=rg.choice([.25,.5,1.],size=(2,N));hor=rg.choice([1,2,3],size=(2,N));prior=[];truth=[];marg=[]
 for car in range(2):
  pl=rg.choice([8,16],N,p=[.55,.45]);ln=rg.choice([1,2,3,5],N);z=rg.normal(size=N)
  b=np.empty((N,S))
  for l,p in itertools.product([1,2,3,5],[8,16]):
   ix=(ln==l)&(pl==p)
   ob=np.digitize(true.mu[l,p][state[car,ix]]+z[ix],true.grid_obs)
   bb=calc.obs[l,p][:,ob].T;b[ix]=bb/bb.sum(1,keepdims=True)
  prior.append(b);marg.append(calc.marg[hor[car]-1]*weight[car,:,None]);truth.append(true.marg[hor[car]-1,state[car]]*weight[car])
 net=truth[0]-truth[1];mb=[np.sum(b*m,axis=1) for b,m in zip(prior,marg)]
 va=np.empty((N,2*nq));info=np.empty_like(va);decision=np.zeros_like(va,dtype=bool);ent_q=np.array([-(xlogy(b,b)).sum(1) for b in calc.q])
 for car in (0,1):
  b=prior[car];v=b*marg[car];eps=rg.normal(0,2,(2,N))
  for j in range(nq):
   t=calc.q[j];L=b@t;H=v@t
   idx=car*nq+j
   # Unnormalized posterior gain multipled by probability of this pair of measured totals.
   gross=(H-L*mb[1-car][:,None])*(1 if car==0 else -1)
   va[:,idx]=np.maximum(gross,0.).sum(1)
   info[:,idx]=-xlogy(L,L).sum(1)-(b@ent_q[j])
   o1,o2=[np.digitize(true.q_mu[j][rep][state[car]]+eps[rep],true.grid_q) for rep in (0,1)]
   code=o1*(len(true.grid_q)+1)+o2
   decision[:,idx]=gross[rows,code]>0
 def choose(score,allowed): return np.array(allowed)[np.argmax(score[:,allowed],axis=1)]
 options={}
 for j,q in enumerate(SHAPES):options[q]=choose(va,[j,nq+j])
 if lock is None:lock=max(SHAPES,key=lambda q:np.mean(net*decision[rows,options[q]]))
 options['best_fixed']=options[lock]
 options['entropy']=choose(info,list(range(2*nq)))
 options['adaptive']=choose(va,list(range(2*nq)))
 options['no_contrast']=choose(va,[i for i in range(2*nq) if i%nq!=1])
 picks={k:decision[rows,q] for k,q in options.items()};picks['none']=mb[0]>mb[1]
 reg={k:np.maximum(net,0)-net*d for k,d in picks.items()}
 actual={k:{'regret':float(x.mean()),'wrong':float(np.mean((picks[k]!=(net>0))&(abs(net)>1.e-9))),'coverage':float(picks[k].mean())} for k,x in reg.items()}
 ref=reg['adaptive'];comparisons={}
 for j in ['entropy','best_fixed','no_contrast','none']:
  diff=reg[j]-ref
  bootstrap=np.random.default_rng(19501)
  sims=[diff[bootstrap.integers(0,N,(100,N))].mean(1) for _ in range(24)]
  comparisons[j]=[float(diff.mean()),*np.quantile(np.concatenate(sims),[.025,.975]).tolist()]
 return {'fixed':lock,'rows':N,'policies':actual,'advantage':comparisons,'selected':np.bincount(options['adaptive']%nq,minlength=nq).tolist()}
if __name__=='__main__':
 hard,soft=Plant(False),Plant(True)
 dev=eval_cases(6000,31214,hard,hard)
 lock=dev['fixed'];z={'dev_best':lock,'normal':eval_cases(8192,916241,hard,hard,lock),'soft':eval_cases(8192,884179,soft,hard,lock)}
 (D/'acquire.json').write_text(json.dumps(z,indent=2))
 for key in ['normal','soft']:print(key,lock,z[key]['policies'],z[key]['advantage'],z[key]['selected'])
