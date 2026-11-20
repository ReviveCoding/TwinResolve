"""Direct ASA-QC on the complete dated facility replays; preserve the previously measured linear-port trajectory separately."""
import os,ctypes as ct,multiprocessing as mp,warnings,json
from pathlib import Path
import numpy as np,pandas as pd
import native_episodes as ne,site_replay as site
R,D,O=ne.R,ne.D,ne.O
def run(args):
 station,law=args;out=O/'native_site_cache';out.mkdir(exist_ok=True);dest=out/f'{station}_{law}.csv'
 if dest.exists():return
 dt,reports,targets,dates,matched,fac,extras=site.design(station);n=len(dt);phase=dt[:,10].astype(int);energy=np.zeros(n);cost=np.zeros(n);past=np.zeros((n,4));periods=np.arange(int(dt[:,0].min()),int(dt[:,1].max()))
 record=np.zeros((n,),int);duration=dt[:,2].copy();des=dt[:,4].copy();cache={};solves=trivial=projections=viol=0;abs_frame=ne.AdaptiveSchedulingAlgorithm([ne.ObjectiveComponent(ne.quick_charge),ne.ObjectiveComponent(ne.equal_share,1e-12)],solver='CLARABEL',max_recompute=1)
 for t in periods:
    active=(t>=dt[:,0])&(t<dt[:,1])
    while True:
      due=active & (record<16) & (reports[np.arange(n),np.minimum(record,15),0]<=t)
      if not due.any():break
      i=np.flatnonzero(due);p=reports[i,record[i]];duration[i]=p[:,1];des[i]=p[:,2];record[i]+=1
    ids=np.flatnonzero(active&(des-energy>.025));cmd=np.zeros(n)
    if len(ids):
      ph=phase[ids];cap=dt[ids,5];remaining=des[ids]-energy[ids];hor=np.maximum(1,np.minimum(72,np.rint(duration[ids])-(t-dt[ids,0]))).astype(int)
      if len(ids)==1:
        # With one EV, positive strictly decreasing quick-charge weights yield a unique earliest first preference.
        pref=np.minimum(cap,remaining/(.208/12));trivial+=1
      else:
        key=tuple(int(x) for x in ph);infra=cache.get(key)
        if infra is None:
            v=len(ids);matrix=np.r_[np.ones((1,v)),np.stack([ph==k for k in range(3)])];infra=ne.single_phase_single_constraint(v,64,allowable_pilots=[np.array([0,32])]*v,is_continuous=np.ones(v,bool));infra.update(constraint_matrix=matrix,constraint_limits=np.array([64,32,32,32]),phases=np.zeros(v),constraint_ids=['feeder','A','B','C']);cache[key]=infra
        ss=ne.session_generator(len(ids),dt[ids,0].astype(int).tolist(),(t+hor).tolist(),des[ids].tolist(),remaining.tolist(),cap.tolist(),station_ids=[str(i) for i in range(len(ids))])
        api=ne.API(dict(period=5,current_time=int(t),infrastructure_info=infra,active_sessions=ss,peak=0));abs_frame.register_interface(api);values=abs_frame.run();pref=np.array([values.get(str(i),[0])[0] for i in range(len(ids))]);solves+=1
      floor=np.minimum(4,np.floor(np.minimum(cap,remaining/(.208/12))/8+1e-8));x=np.zeros(len(ids));pc=np.zeros(3)
      for _ in range(8):
        delta=2*(np.clip(pref,0,32)-x)/8-1;delta[(x/8>=floor)|(pc[ph]>=4)]=-np.inf;i=delta.argmax()
        if delta[i]<=0:break
        x[i]+=8;pc[ph[i]]+=1
      cmd[ids]=x;projections+=int(np.max(abs(x-pref))>1e-4)
    viol+=int(cmd.sum()>64.0001 or np.max(np.bincount(phase,weights=cmd,minlength=3))>32.0001 or np.any(cmd>dt[:,5]))
    past=np.roll(past,1,axis=1);past[:,0]=cmd;lag=dt[:,8].astype(int);allowed=cmd.copy()
    for d in range(1,4):allowed=np.where(lag>=d,np.minimum(allowed,past[:,d]),allowed)
    soc=dt[:,9]+(1-dt[:,9])*energy/dt[:,3];curve=np.where(soc<=dt[:,7],1.,np.maximum(.1,(np.maximum(0,1-soc)/(1-dt[:,7]))**1.35));cap=dt[:,6]*curve;ava=np.minimum(allowed,cap)
    if law!='legacy':
        live=(cmd>0)
        for d in range(1,4):live&=(lag<d)|(past[:,d]>0)
        ideal=np.minimum(cmd,cap);prior=np.minimum(cap,past[:,1]);sec=4 if law=='live4' else 14
        ava=np.where((lag>0)&live,ideal-sec/300*np.maximum(0,ideal-prior),ava)
    e=np.where(active,np.minimum(np.maximum(0,dt[:,3]-energy),ava*.208/12),0);energy+=e;cost+=e*ne.price(t)
 rows=[]
 for ds in sorted(set(dates)):
    for target,name in enumerate(['declared_timestamped','delivered_proxy']):
        ix=(dates==ds)&np.isfinite(targets[:,target]);gap=np.maximum(0,targets[ix,target]-energy[ix]);rows.append([f'T.{station}_{law}.ASAQC',ds,name,int(ix.sum()),gap.mean(),cost[ix].mean(),(gap<=.5).mean(),energy[ix].sum(),viol])
 assert viol==0
 pd.DataFrame(rows,columns='id date target n unmet cost service total_kWh issued_violations'.split()).to_csv(dest,index=False)
 (out/f'{station}_{law}.json').write_text(json.dumps(dict(site=station,law=law,source_solves=solves,analytical_singletons=trivial,projected_ticks=projections,violations=viol,observed_sessions=n)))
 print(station,law,len(periods),solves,trivial,flush=True)
def main():
 w=[(s,l) for s in ('Caltech','JPL') for l in ('legacy','live4','live14')]
 with mp.get_context('fork').Pool(4) as pool:pool.map(run,w)
 root=O/'native_site_cache';v=pd.concat([pd.read_csv(root/f'{s}_{l}.csv') for s,l in w],ignore_index=True);v.to_csv(O/'site_native_qc.csv.gz',index=False)
 pd.DataFrame([json.loads((root/f'{s}_{l}.json').read_text()) for s,l in w]).to_csv(O/'site_native_qc_solves.csv',index=False)
if __name__=='__main__':
 warnings.filterwarnings('ignore');main()
