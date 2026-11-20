"""Integrate the learned pre-query value, recurrent facility graph and held-out interval calibration."""
from pathlib import Path
import ctypes as ct,sys,json,os,time,subprocess
import numpy as np,pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
import native as nt,decision_queries as q,grouped_fleet as g,fleet_batch as f
R,D,O=nt.R,nt.D,nt.O
def build():
 s=(R/'src/graph_dispatch.cpp').read_text()
 s=s.replace('double NN[6][428]{};','double NN[6][428]{};double avg_margin[5][5][5]{};')
 s=s.replace('double mar=weights[0][80+int(direction)];','double mar=.25*avg_margin[now][measured][high];')
 s+='\nextern "C" void set_five_min_margin(const double*p){std::memcpy(avg_margin,p,sizeof(avg_margin));}'
 p=R/'src/integrated_cpp.cc';p.write_text(s);subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC','-I',str(R/'archive/src'),str(p),'-o',str(R/'src/integrated_lib.tmp.so')],check=True);(R/'src/integrated_lib.tmp.so').replace(R/'src/integrated_lib.so')
 f0=np.load(D/'field_fresh.npz');role=f0['role'];z=np.load(D/'field_predictions.npz');M=z['pred'][:,:len(role)];pp=M[list(z['names']).index('lstmDualABC')];phys=M[list(z['names']).index('physical')];static=f0['static'];pr=np.c_[static[:,3],pp,phys[:,2],phys[:,2],phys[:,2]]
 avg=np.trapezoid(pr,[0,4,12,24,60,120,300],axis=1)/300;valid=np.isfinite(f0['ah5']);err=avg-f0['ah5']*12
 margin=np.zeros((5,5,5));cal=(role=='cal')&valid;tr=(role=='train')&valid
 for i,j,k in np.ndindex(margin.shape):
    direction=np.sign(k-i);base=cal & (np.sign(static[:,2])==direction);base=base if base.sum()>=10 else cal
    sat=base & ((abs(static[:,0]-static[:,3])<1)==(abs(i-j)<1));base=sat if sat.sum()>=15 else base
    # Inflate training half-width, then calibrate its signed lower endpoint on held-out measured Ah.
    width=np.quantile(abs(err[tr]),.8)*1.3
    corrected=width+np.quantile(err[base]-width,.9)
    margin[i,j,k]=max(0.,corrected)
 np.save(D/'five_min_margin.npy',margin)
def coeff(r):
 p=D/f'integrated_par_{r}.npz'
 if p.exists():return dict(np.load(p))
 tr=q.getdata(0,r);lab=q.labels(0,r,tr);dv=q.getdata(1,r);z=q.getdata(3,r);ys=lab[:,:,:1]-lab[:,:,1:]
 model=ExtraTreesRegressor(n_estimators=64,max_features=.85,min_samples_leaf=32,n_jobs=1,random_state=18241).fit(tr['features'].reshape(-1,tr['features'].shape[-1]),ys.reshape(-1,3))
 v=model.predict(z['features'].reshape(-1,z['features'].shape[-1])).reshape(z['mask'].shape);selected=q.selected(v,z['mask'],4,np.ones(3,bool),r,731)
 n=len(v);ix=np.arange(n)[:,None],np.arange(8);value=np.ascontiguousarray(z['coef'][ix[0],ix[1],selected],'d')
 out=dict(par=value,before=z['coef'][:,:,0],selected=selected);np.savez_compressed(p,**out);return out
def init(r):
 lib=ct.CDLL(str(R/'src/integrated_lib.so'));nt.lib();nt.sol=lib.replay_sensitivity;nt.sol.argtypes=[nt.fp,ct.c_int,nt.fp,ct.c_int,nt.fp,ct.c_int,ct.c_int,ct.c_int,ct.c_double,nt.ip,ct.c_int];nt.conf=lib.configure;nt.conf.argtypes=[ct.c_int]*5+[ct.c_double,ct.c_ulonglong,ct.c_int];nt.load=lib.load_tables;nt.load.argtypes=[nt.fp]*5;nt.tables(r)
 lib.set_five_min_margin.argtypes=[nt.fp];lib.set_five_min_margin(np.ascontiguousarray(np.load(D/'five_min_margin.npy'),'d'));lib.set_network.argtypes=[nt.fp];lib.set_network(np.ascontiguousarray(np.load(D/f'gnn_{r}.npy'),'d'));g.reset=lib.clear_cache;g.reset.argtypes=[];g.reset.restype=None
def main():
 build();orig=f.configure_data;old=f.policy_info;g.initialize=init
 def cfg(s,r,e):
    orig(s,r,e);z=coeff(r);f.params['integrated']=np.ascontiguousarray(z['par'],'d')
 def info(a):
    if a.startswith('FULLintegrated'):
        p=list(old('FULL'));p[4]=31;p[6]='integrated'
        if '_' in a:p[8]=float(a.rsplit('_',1)[1])
        return tuple(p)
    return old(a)
 f.configure_data=cfg;f.policy_info=info
 for r in [0,1]:
    g.run(3,r,'legacy',['FULLintegrated','FULLintegrated_0','FULLintegrated_0.5','FULLintegrated_2'],int(os.environ.get('WORKERS',3)))
if __name__=='__main__':main()
