"""Replay v2 with the frozen policy source, three historical seeds and the new independent fleets."""
from pathlib import Path
import os,sys,json,numpy as np,multiprocessing as mp
R=Path(__file__).resolve().parents[1];D=R/'data';O=R/'results/panel';C=R/'cache'
L=Path(os.environ.get('TWIN_SOLUTION','/tmp/twin-exec487/solution/TwinResolve_Solutions')).resolve()
for k,v in {'TWIN_BASE':'inputs/base','TWIN_PRIOR':'inputs/prior','TWIN_CAL':'inputs/simulation_calibration.csv','TWIN_MENU_PROJECT':'inputs/menu'}.items():os.environ[k]=str(L/v)
sys.path.insert(0,str(L));import bankrun as br,kernel as ker
NAMES=['old4h','neutral6h','tariff6h','uniformJoint','sameInfoJoint','costmix']
def parameters(x,stress):
    temp=np.stack([.55*x[...,6]+.45*x[...,5],.55*x[...,9]+.45*x[...,10],np.log(np.clip(x[...,16]/.9,.33,1.12)),x[...,15]],axis=-1)
    coeff=np.array([[0,0],[1,0],[0,1],[1,1],[.5,.5],[.5,0],[0,.5]])
    expanded=np.array([[a,a,b,b] for a,b in coeff]);expanded=np.where(expanded==1,.7346364154035145,np.where(expanded==.5,.5170001133166202,0))
    t=np.clip(temp[...,None,:]*expanded,[-.7,-.6,-1,0],[.6,.6,.11,3]);dummy=np.concatenate([t,np.full((*t.shape[:-1],1),stress)],axis=-1)
    return np.stack([dummy,dummy],axis=3)
def task(i,return_seed_gaps=False):
  oldseed=np.empty((8,2,3,8));out=np.empty((8,2,6,14),'f');w=np.array([.6198332248075243,.20568630160728132,.17448047358519436])
  for j in range(8):
    for k in range(2):
      a=theta[i,j];day=days[i,j,k];dow=int((i*16+j*2+k)%7)
      specs=[(0,'n4'),(0,'n6'),(0,'h6q6'),(3,'n4'),(2,'n4'),(0,'h4_price'),(0,'h6_price'),(1,'h6_price')]
      by={}
      for h in (4,6):
        pick=[l for l,(a0,rule) in enumerate(specs) if ker.RULES[rule][0]==h]
        pars=np.stack([[ker.spec(seed[md],rule) for seed in a] for md,rule in [specs[l] for l in pick]])
        un,rev=np.unique(pars.reshape(-1,19).round(10),axis=0,return_inverse=True)
        ob=ker.score(day,un,dow,h)[rev].reshape(len(pick),3,-1)
        for idx,z in zip(pick,ob):
            gaps=np.maximum(0.,day[None,:,3]-z[:,8:16]);assert np.max(abs(z[:,0]-gaps.mean(1)))<1e-7
            if idx==0:oldseed[j,k]=gaps
            by[idx]=np.c_[z[:,:6],gaps].mean(0)
      for z in range(5):out[j,k,z]=by[z]
      out[j,k,5]=sum(by[5+z]*w[z] for z in range(3))
  return (out,oldseed) if return_seed_gaps else out
def main():
 global theta,days
 import subprocess
 subprocess.run([sys.executable,str(L/'build_reproduction.py')],cwd=L,check=True)
 ker.init();m=br.load_models()
 for reg in (0,1):
    z=np.load(D/f'cohort_3_{reg}.npz');x=z['x'];days=z['day'];n=len(x);parts=[]
    for start in range(0,n,64):
        xx=x[start:start+64];t=parameters(xx,reg);v,_=br.routes('stress' if reg else 'confirmation',xx,t,m);parts.append(v[:,:,:,[br.MODES.index(k) for k in ('v2','menu','matched','uniform')]])
    theta=np.concatenate(parts)
    with mp.get_context('fork').Pool(int(os.environ.get('WORKERS',3))) as pool:a=np.stack(list(pool.imap(task,range(n),chunksize=5)))
    h=np.load(C/f'3_{reg}_legacy_H0735.npy');assert not a[...,4].any()
    for j,name in enumerate(NAMES):
        b=a[:,:,:,j];diff=(b[...,6:14]-h).reshape(n,-1);k=diff.shape[1]*.1;m0=int(k);sr=np.sort(diff,-1);tail=(sr[:,-m0:].sum(-1)+(k-m0)*sr[:,-m0-1])/k
        vals=np.c_[b[...,:6].mean((1,2)),(diff>.1).mean(1),tail,np.full((n,2),np.nan)]
        np.savez_compressed(O/f'3_{reg}_legacy_{name}.npz',panels=vals,n=n)
    print(reg,n,NAMES,flush=True)
if __name__=='__main__':main()
