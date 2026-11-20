"""Measure per-car harm relative to the historical four-hour controller using identical latent fleet cases."""
import numpy as np,pandas as pd,json,os,multiprocessing as mp
import legacy_timing as lt,integrated as it,native as nt,fleet_batch as f
R,D,O=nt.R,nt.D,nt.O
def worker(r):
 lt.ker.init();it.init(r)
def group(span):
 begin,end=span;stats=np.zeros((end-begin,10))
 for p in range(begin,end):
    dif=[];each=[];rec=[]
    for j in range(8):
      params=np.stack([lt.ker.spec(x,'n4') for x in oldpar[p,j]]);unique,inv=np.unique(params.round(10),axis=0,return_inverse=True)
      for k in (0,1):
        day=f.days[p,j,k];dow=(p*16+j*2+k)%7;w=lt.ker.score(day,unique,dow,4)[inv];y,logs=nt.run(day,integ[p,j],f.starts[p,j,k],7,0,1,72,1,1.,(p*8+j)*2+k+r0*530739,31,4,0)
        oldgap=np.maximum(0.,day[None,:,3]-w[:,8:16]);assert np.max(abs(oldgap.mean(1)-w[:,0]))<1e-7;meanold=oldgap.mean(0);v=y[6:14];dif.extend(v-meanold);each.extend((v[None,:]-oldgap).ravel());rec.append([w[:,0].mean(),y[0],w[:,1].mean(),y[1],w[:,2].mean(),y[2],y[4]])
    d=np.array(dif);s=np.sort(d);assert len(d)==128
    stats[p-begin]=[*np.mean(rec,0),(d>.1).mean(),(np.asarray(each)>.1).mean(),(s[-12:].sum()+.8*s[-13])/12.8]
 return begin,stats
def main():
 global oldpar,integ,r0
 models=lt.br.load_models();rows=[]
 for r in (0,1):
    r0=r;f.configure_data(3,r,'legacy');z=it.coeff(r);integ=z['par'];ls=[];n=len(f.days)
    for start in range(0,n,64):
        xx=f.X[start:start+64];theta=lt.parameters(xx,r);v,_=lt.br.routes(('confirmation','stress')[r],xx,theta,models);ls.append(v[:,:,:,lt.br.MODES.index('v2')])
    oldpar=np.concatenate(ls);all=np.empty((n,10));todo=[(i,min(i+32,n)) for i in range(0,n,32)]
    with mp.get_context('fork').Pool(4,initializer=worker,initargs=(r,)) as pool:
        for i,st in pool.imap_unordered(group,todo):all[i:i+len(st)]=st
    old=np.load(O/'panel'/f'3_{r}_legacy_old4h.npz')['panels'];cand=np.load(O/'panel'/f'3_{r}_legacy_FULLintegrated.npz')['panels']
    olddev=float(np.max(abs(all[:,0]-old[:,0])));newdev=float(np.max(abs(all[:,1]-cand[:,0])));assert max(olddev,newdev)<5e-5,(olddev,newdev)
    np.savez_compressed(O/f'old4h_full_harm_{r}.npz',panels=all)
    d=np.column_stack([all[:,0]-all[:,1],all[:,3]-all[:,2],100*(all[:,5]-all[:,4]),all[:,7],all[:,8],all[:,9]]);labels=['gain_kWh','extra_cost','service_gain_pp','harm_vs_seedmean_over_point1','mean_seedwise_harm_over_point1','mean_within_panel_CVaR10']
    rng=np.random.default_rng([593441,r]);sims=np.concatenate([d[rng.integers(0,n,size=(50,n))].mean(1) for _ in range(200)]);cis=np.quantile(sims,[.025,.975],axis=0)
    for i,label in enumerate(labels):rows.append([('normal','stress')[r],label,n,d[:,i].mean(),cis[0,i],cis[1,i],olddev,newdev])
    pd.DataFrame(rows,columns='regime metric panels value lo hi old_parity_kWh integrated_parity_kWh'.split()).to_csv(O/'historical_release_guards.csv',index=False)
    print(r,n,olddev,newdev,flush=True)
if __name__=='__main__':main()
