"""Closed-loop shadow experiment with joint integer plans in 32 distinct worlds at each replan. Never use a future test label as a forecast."""
import math,itertools,os,multiprocessing as mp
import numpy as np,pandas as pd
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix
import native as nt,fleet_batch as f
R,D,O=nt.R,nt.D,nt.O
def prices(t):
 hour=np.asarray(t)%288//12;return np.where((hour>=16)&(hour<21),.36,np.where((hour>=10)&(hour<15),.09,.18))
def actuate(day,past,energy,t,cmd,r):
 active=(t>=day[:,0])&(t<day[:,1]);past=np.roll(past,1,axis=1);past[:,0]=cmd
 lag=day[:,8].astype(int);allowed=np.array([min(row[:l+1]) for row,l in zip(past,lag)])
 soc=day[:,9]+(1-day[:,9])*energy/day[:,3];curve=np.where(soc<=day[:,7],1.,np.maximum(.10,(np.maximum(0,1-soc)/(1-day[:,7]))**1.35))
 if r:
    curve=np.where(soc<=day[:,7],1.,np.maximum(.08,(1-soc)/(1-day[:,7])));rise=past[:,1:]@np.array([.45,.30,.25]);allowed=np.where(lag>0,np.minimum(cmd,.55*allowed+.45*rise),allowed)
 meter=np.where(active,np.minimum(allowed,day[:,6]*curve),0);e=np.minimum(np.maximum(0,day[:,3]-energy),meter*.208/12);return past,energy+e,e*12/.208
def warm(day,t0,r):
 e=np.zeros(8);past=np.zeros((8,4));meter=np.zeros(8);phase=day[:,10].astype(int)
 for t in range(int(day[:,0].min()),t0):
    cmd=np.zeros(8);act=np.flatnonzero((t>=day[:,0])&(t<day[:,1]));order=np.roll(act,-(t%max(1,len(act))));pc=np.zeros(3)
    for round0 in range(4):
        for i in order:
            if cmd.sum()<=56 and pc[phase[i]]<=24 and cmd[i]+8<=day[i,5]:cmd[i]+=8;pc[phase[i]]+=8
    past,e,meter=actuate(day,past,e,t,cmd,r)
 return past,e,meter
def plan(day,ids,t,r,p,z,past,energy,meter,coeff,hcoeff,table,seed):
 n=len(ids);S=32;base=day[ids];dur=np.maximum(1,np.rint(base[:,2]*np.exp(coeff[0])-(t-base[:,0])));need=np.maximum(0,base[:,4]*np.exp(coeff[1])-energy[ids])
 dep=np.clip(np.rint(dur[None,:]*(z[:,:,1]-z[:,:,0])/z[:,:,2]),1,72).astype(int);H=int(dep.max());target=need[None,:]*z[:,:,3]/z[:,:,4]
 amps=np.minimum(4,np.floor(base[:,5]/8)).astype(int);phase=base[:,10].astype(int);supply=np.empty((S,n,5));href=np.empty((S,n));q=np.arange(5)
 for i,j in enumerate(ids):
    prev=int(np.clip(np.rint(past[j,0]/8),0,4));last=int(np.clip(np.rint(meter[j]/8),0,4))
    supply[:,i]=np.clip(table[p,prev,last,:][None,:]*(z[:,i,6]/z[:,i,5])[:,None],0,8*q)*.208/12;supply[:,i,0]=0
 for s in range(S):
    # Hypothetical continuation of the frozen H policy within each training world. This uses no future true demand/dwell from the test day.
    a=z[s].copy();a[:,0]=t;a[:,1]=t+dep[s];a[:,2]=np.maximum(1,base[:,2]-(t-base[:,0]));a[:,3]=np.maximum(.001,target[s]);a[:,4]=np.maximum(.001,base[:,4]-energy[ids]);a[:,5]=base[:,5];a[:,6]=np.clip(base[:,5]*z[s,:,6]/z[s,:,5],1,32);a[:,10]=phase
    y=np.empty(6+n);logs=np.zeros(6,'i');nt.conf(0,0,0,48,3,1.,seed,-1);nt.sol(np.ascontiguousarray(a),n,hcoeff,1,y,t,0,0,0.,logs,0);href[s]=np.maximum(0,a[:,3]-y[6:])
 size=n*H*5;dim=size+2*S*n;grid=np.arange(size).reshape(n,H,5);rr=[];cc=[];vv=[];lo=[];hi=[];obj=np.zeros(dim);tar=prices(t+np.arange(H))
 def add(ix,val,l,h):
    rr.extend([len(lo)]*len(ix));cc.extend(ix);vv.extend(val);lo.append(l);hi.append(h)
 for i,k in itertools.product(range(n),range(H)):add(grid[i,k],np.ones(5),1.,1.)
 for k in range(H):
    for sub,lim in [(np.arange(n),8)]+[(np.flatnonzero(phase==ph),4) for ph in range(3)]:
        if len(sub):add(grid[sub,k,:].ravel(),np.tile(q,len(sub)),-np.inf,lim)
 for s,i in itertools.product(range(S),range(n)):
    d=dep[s,i];ix=grid[i,:d].ravel();v=np.tile(supply[s,i],d);idx=size+s*n+i;j=idx+S*n
    add(np.r_[ix,idx],np.r_[v,1.],target[s,i],np.inf);add(np.r_[ix,j],np.r_[v,1.],href[s,i],np.inf)
    obj[ix]+=v*np.repeat(tar[:d],5)/S;obj[idx]=1/S;obj[j]=.15/S
 ub=np.r_[np.ones(size),np.full(2*S*n,np.inf)]
 for i in range(n):ub[grid[i,:,amps[i]+1:]]=0
 cons=LinearConstraint(coo_matrix((vv,(rr,cc)),shape=(len(lo),dim)).tocsr(),lo,hi);m=milp(obj,integrality=np.r_[np.ones(size),np.zeros(2*S*n)],bounds=Bounds(np.zeros(dim),ub),constraints=cons,options={'time_limit':8,'mip_rel_gap':.005,'threads':1})
 valid=m.x is not None;first=np.rint(m.x[grid[:,0,:]]@q)*8 if valid else np.zeros(n)
 assert first.sum()<=64 and all(first[phase==k].sum()<=32 for k in range(3)) and np.all(first<=8*amps)
 return first,int(m.status),valid,m.fun,getattr(m,'mip_gap',None),H
def worker(args):
 r,panel,j,k,p=args;nt.lib();nt.tables(r);train=np.load(D/f'cohort_0_{r}.npz')['day'].reshape(-1,8,11);day=np.load(D/f'cohort_3_{r}.npz')['day'][panel,j,k];params=np.load(D/f'pars_3_{r}.npz');coef=params['mix'][panel,j];hcoef=params['fixed'][panel,j];table=np.load(D/'current_lookup.npy');rg=np.random.default_rng([517192,r,panel,j,k]);worlds=train[rg.choice(len(train),32,replace=False)]
 # Observable event trigger: the fourth actual arrival. Both predictors share the entire prior path and training draws.
 t0=int(np.sort(day[:,0])[3]);past,energy,meter=warm(day,t0,r);rows=[]
 for t in range(t0,t0+4):
    ids=np.flatnonzero((day[:,0]<=t)&(day[:,1]>t)&(day[:,4]*np.exp(coef[1])-energy>.025));cmd=np.zeros(8);val=np.nan;gap=np.nan;status=0;ok=True;H=0
    if len(ids):cmd[ids],status,ok,val,gap,H=plan(day,ids,t,r,p,worlds[:,ids],past,energy,meter,coef,hcoef,table,1000+panel)
    past,e,meter=actuate(day,past,energy,t,cmd,r);deliv=e.sum()-energy.sum()
    rows.append([r,panel,j,k,p,t-t0,len(ids),H,32,status,ok,val,gap,deliv,deliv*prices(t),str(tuple(cmd.astype(int).tolist()))]);energy=e
 return rows
def main():
 import warnings
 warnings.filterwarnings('ignore',message='Unrecognized options')
 work=[(r,p,j,0,v) for r in (0,1) for p,j in [(0,0),(1,2)] for v in (0,1)];items=[]
 with mp.get_context('fork').Pool(2) as pool:
    for rows in pool.imap_unordered(worker,work):items.extend(rows);pd.DataFrame(items,columns='regime panel case day predictor step active_EV horizon_slots scenarios solver_status feasible objective relative_gap delivered_kWh cost_USD issued_A'.split()).to_csv(O/'rolling_joint_reference.csv',index=False)
if __name__=='__main__':main()
