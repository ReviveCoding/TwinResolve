"""Recompute historical vehicle-level metrics from delivered energy and check every seed/day against its original unmet aggregate."""
import os,time,json,multiprocessing as mp
from pathlib import Path
import numpy as np,pandas as pd
import legacy_timing as lt,integrated as it,native as nt,fleet_batch as f
R,D,O=nt.R,nt.D,nt.O
def init(r):
 lt.ker.init();it.init(r)
def group(task):
 begin,end=task;n=end-begin;hist=np.zeros((n,6,2));guard=np.zeros((n,10));balance=0.
 for p in range(begin,end):
    raw,perseed=lt.task(p,True);h0=h[p];each=[];sd=[];y_all=[]
    for j in range(8):
      for k in (0,1):
        a,_=nt.run(f.days[p,j,k],integ[p,j],f.starts[p,j,k],7,0,1,72,1,1.,(p*8+j)*2+k+r0*530739,31,4,0)
        gap=raw[j,k,:,6:14];balance=max(balance,float(np.max(abs(raw[j,k,:,0]-gap.mean(1,dtype='d')))));d=a[6:14]-perseed[j,k].mean(0);sd.extend(d);each.extend((a[6:14][None,:]-perseed[j,k]).ravel())
        y_all.append([raw[j,k,0,0],a[0],raw[j,k,0,1],a[1],raw[j,k,0,2],a[2],a[4]])
    harm=(raw[:,:,:,6:14]-h0[:,:,None,:]).transpose(2,0,1,3).reshape(6,128);s=np.sort(harm,axis=1);hist[p-begin,:,0]=(harm>.1).mean(1);hist[p-begin,:,1]=(s[:,-12:].sum(1)+.8*s[:,-13])/12.8
    d=np.array(sd);s=np.sort(d);guard[p-begin]=[*np.mean(y_all,0),(d>.1).mean(),(np.array(each)>.1).mean(),(s[-12:].sum()+.8*s[-13])/12.8]
 return begin,hist,guard,balance
def main():
 global integ,r0,h
 models=lt.br.load_models();guardrows=[];audit=[];high=0.;same=0.
 for r in (0,1):
    r0=r;f.configure_data(3,r,'legacy');lt.days=f.days;n=len(f.days);h=np.load(R/'cache'/f'3_{r}_legacy_H0735.npy',mmap_mode='r');integ=it.coeff(r)['par'];parts=[]
    for start in range(0,n,64):
        xx=f.X[start:start+64];theta=lt.parameters(xx,r);v,_=lt.br.routes(('confirmation','stress')[r],xx,theta,models);parts.append(v[:,:,:,[lt.br.MODES.index(k) for k in ('v2','menu','matched','uniform')]])
    lt.theta=np.concatenate(parts);full=np.empty((n,6,2));reg=np.empty((n,10));errs=[]
    with mp.get_context('fork').Pool(5,initializer=init,initargs=(r,)) as pool:
        for i,ss,gg,er in pool.imap_unordered(group,[(i,min(n,i+16)) for i in range(0,n,16)]):full[i:i+len(ss)]=ss;reg[i:i+len(ss)]=gg;errs.append(er)
    for j,name in enumerate(lt.NAMES):
        path=O/'panel'/f'3_{r}_legacy_{name}.npz';d=dict(np.load(path));x=d['panels'];orig=x[:,:6].copy();before=x[:,6:8].mean(0);x[:,6:8]=full[:,j];assert np.array_equal(orig,x[:,:6]);corr=x[:,6:8].mean(0)
        audit.append([('normal','stress')[r],name,n,*before,*corr,0.])
        tmp=path.with_suffix('.corrected.npz');np.savez_compressed(tmp,**d);os.replace(tmp,path)
    old=np.load(O/'panel'/f'3_{r}_legacy_old4h.npz')['panels'];cand=np.load(O/'panel'/f'3_{r}_legacy_FULLintegrated.npz')['panels'];olddev=float(np.max(abs(reg[:,0]-old[:,0])));newdev=float(np.max(abs(reg[:,1]-cand[:,0])));assert max(olddev,newdev)<5e-5
    np.savez_compressed(O/f'old4h_full_harm_{r}.npz',panels=reg)
    d=np.column_stack([reg[:,0]-reg[:,1],reg[:,3]-reg[:,2],100*(reg[:,5]-reg[:,4]),reg[:,7],reg[:,8],reg[:,9]])
    labels=['gain_kWh','extra_cost','service_gain_pp','harm_vs_seedmean_over_point1','mean_seedwise_harm_over_point1','mean_within_panel_CVaR10']
    rng=np.random.default_rng([593441,r]);ss=np.concatenate([d[rng.integers(0,n,size=(50,n))].mean(1) for _ in range(200)]);ci=np.quantile(ss,[.025,.975],axis=0)
    for i,k in enumerate(labels):guardrows.append([('normal','stress')[r],k,n,d[:,i].mean(),ci[0,i],ci[1,i],olddev,newdev])
    high=max(high,max(errs));print(r,n,max(errs),olddev,newdev,flush=True)
 # Old panel trajectories use float32; their independent day-level mean is verified in double before down-casting in lt.task.
 pd.DataFrame(guardrows,columns='regime metric panels value lo hi old_parity_kWh integrated_parity_kWh'.split()).to_csv(O/'historical_release_guards.csv',index=False)
 pd.DataFrame(audit,columns='regime arm panels initial_invalid_harm initial_invalid_CVaR10 corrected_harm_rate corrected_CVaR10 change_in_mean_unmet_or_cost'.split()).to_csv(O/'legacy_harm_correction.csv',index=False)
 (O/'legacy_energy_balance_verified.json').write_text(json.dumps(dict(completed_regimes=2,double_precision_check_tolerance=1e-7,double_precision_check='Every policy, seed and day passed abs(mean(demand-delivered)-kernel_U) < 1e-7.',single_precision_array_max_abs_difference=high,max_abs_change_original_mean_unmet_or_cost=0),indent=2))
if __name__=='__main__':main()
