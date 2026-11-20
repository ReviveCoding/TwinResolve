"""Full extensive-form integer scheduling check on deterministic locked decision snapshots."""
from pathlib import Path
import itertools,numpy as np,pandas as pd
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import lil_matrix,vstack
R=Path(__file__).resolve().parents[1];D=R/'data';O=R/'results'
def formulate(day,r,reg,p1,scenarios,table):
    # Only arrivals, current commands, measured prior current and originally forecast demand/dwell
    # are available. Hidden EV limits, actual request and final departures do not enter this optimization.
    ids=np.argsort(day[:,0],kind='stable')[:3];t=int(max(day[ids,0]));base=day[ids];N=len(ids);S=32;H=72
    pl=np.array([8.,16.,8.]);last=np.array([8.,12.,6.]);q=np.arange(5)
    duration=np.maximum(1,np.rint(base[:,2]-(t-base[:,0])));req=np.maximum(1,base[:,4]-(t-base[:,0])*.14)
    dep=np.clip(np.rint(scenarios[:,:,1]*duration),1,H).astype(int);target=req*scenarios[:,:,0];amps=np.minimum(4,np.rint(base[:,5]/8)).astype(int)
    supply=np.empty((S,N,5))
    for i in range(N):
        lookup=table[p1,int(pl[i]/8),int(np.rint(last[i]/8)),:]
        supply[:,i,:]=np.clip(lookup[None,:]*scenarios[:,i,2,None],0,q*8)*.208/12
        supply[:,i,0]=0
    # A feasible 8 A per connected EV is the snapshot service reference; its definition is recorded separately from fleet H@0.735.
    href=np.minimum(target,supply[:,:,1]*dep)
    size=N*H*5;dim=size+2*S*N;idx=np.arange(size).reshape(N,H,5)
    a=lil_matrix((N*H+4*H+2*S*N,dim));lo=[];hi=[];row=0
    for i in range(N):
        for k in range(H):
            a[row,idx[i,k]]=1;lo.append(1);hi.append(1);row+=1
    for k in range(H):
        for group,limit in [(list(range(N)),8)]+[(np.flatnonzero(base[:,10]==h),4) for h in range(3)]:
            for i in group:a[row,idx[i,k]]=q
            lo.append(-np.inf);hi.append(limit);row+=1
    cost=np.zeros(dim);hours=(t+np.arange(H))%288//12
    pr=np.where((hours>=16)&(hours<21),.36,np.where((hours>=10)&(hours<15),.09,.18))
    for s,i in itertools.product(range(S),range(N)):
        ix=idx[i,:dep[s,i]].ravel();values=np.tile(supply[s,i],dep[s,i]);cost[ix]+=values*np.repeat(pr[:dep[s,i]],5)/S
        slot=s*N+i;late=size+slot;harm=size+S*N+slot
        for v,thr in [(late,target[s,i]),(harm,href[s,i])]:
            a[row,ix]=values;a[row,v]=1;lo.append(thr);hi.append(np.inf);row+=1
        cost[late]=1/S;cost[harm]=.15/S
    ub=np.full(dim,np.inf)
    for i in range(N):ub[idx[i,:,amps[i]+1:]]=0
    ub[:size]=np.minimum(ub[:size],1)
    return cost,Bounds(np.zeros(dim),ub),LinearConstraint(a.tocsr(),lo,hi),size,idx
def main():
    lookup=np.load(D/'current_lookup.npy');records=[]
    for r in (0,1):
        train=np.load(D/f'cohort_0_{r}.npz')['day'].reshape(-1,8,11);test=np.load(D/f'cohort_3_{r}.npz')['day']
        for j in range(3):
            z=train[np.random.default_rng([817734,r,j]).choice(len(train),32,replace=False),:3]
            sc=np.stack([z[:,:,3]/z[:,:,4],(z[:,:,1]-z[:,:,0])/z[:,:,2],z[:,:,6]/z[:,:,5]],-1)
            for p in (0,1):
                c,b,a,size,ix=formulate(test[j,0,0],j,r,p,sc,lookup);lp=milp(c,bounds=b,constraints=a,options={'time_limit':45})
                integer=np.r_[np.ones(size),np.zeros(len(c)-size)];m=milp(c,integrality=integer,bounds=b,constraints=a,options={'time_limit':60,'mip_rel_gap':.001})
                first=None if m.x is None else np.rint(m.x[ix[:,0]]@np.arange(5)).astype(int).tolist()
                if m.x is not None and lp.fun is not None:assert m.fun>=lp.fun-1e-6
                records.append(dict(regime=r,case=j,predictor=('P0','P1')[p],scenarios=32,horizon=72,ev=3,status=int(m.status),feasible=m.x is not None,objective=m.fun,lp_bound=lp.fun,mip_bound=getattr(m,'mip_dual_bound',None),relative_gap=getattr(m,'mip_gap',None),first_units=str(first)))
                pd.DataFrame(records).to_csv(O/'stochastic_snapshot.csv',index=False);print(r,j,p,m.status,m.fun,flush=True)
if __name__=='__main__':main()
