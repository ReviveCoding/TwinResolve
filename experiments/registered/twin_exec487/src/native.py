from pathlib import Path
import ctypes as ct, numpy as np,os,sys,subprocess
R=Path(__file__).resolve().parents[1]
D=R/'data';O=R/'results';WORK=R/'cache';WORK.mkdir(exist_ok=True)
fp=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS');ip=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
i=ct.c_int
def lib(path=None):
 global sol,conf,features,load
 q=ct.CDLL(str(path or R/'src/dispatch.so'));sol=q.replay_sensitivity
 sol.argtypes=[fp,i,fp,i,fp,i,i,i,ct.c_double,ip,i];sol.restype=None
 conf=q.configure;conf.argtypes=[i,i,i,i,i,ct.c_double,ct.c_ulonglong,i];conf.restype=None
 features=q.get_features;features.argtypes=[fp];features.restype=i
 load=q.load_tables;load.argtypes=[fp]*5;load.restype=None
def scenario_ratios(s):
 return np.stack([np.median(s[:,:,3]/s[:,:,4],1),np.median((s[:,:,1]-s[:,:,0])/s[:,:,2],1),np.median(s[:,:,6]/s[:,:,5],1)],1)
def tables(reg):
 lut=np.load(D/'current_lookup.npy') if (D/'current_lookup.npy').exists() else np.full((2,5,5,5),16.)
 r=np.load(D/f'cohort_0_{reg}.npz')['day']
 cases=r.reshape(-1,8,11);sel=np.random.default_rng([770013,reg]).choice(len(cases),32,replace=False)
 # Preserve within-day and cross-feature correlations of the historical fleet scenarios.
 rat=scenario_ratios(cases[sel])
 mfile=D/f'heads_{reg}.npz'
 if mfile.exists():
    h=np.load(mfile);w,mu,sd=h['weights'],h['center'],h['scale']
 else:w=np.zeros((16,90));mu=np.zeros(90);sd=np.ones(90)
 if (D/'current_margin.npy').exists():w[0,80:82]=np.load(D/'current_margin.npy')
 load(*[np.ascontiguousarray(a,'d') for a in (lut,rat,w,mu,sd)])
def run(day,par,start,mode=0,sc=0,p1=0,h=48,cad=3,cost=1.,seed=1,rule=0,budget=0,th=.075,law=0,force=-1):
 conf(mode,sc,p1,h,cad,cost,int(seed),force);out=np.empty(14);logs=np.zeros(6,'i')
 sol(day,8,par,1,out,int(start),rule,budget,th,logs,law)
 return out,logs
