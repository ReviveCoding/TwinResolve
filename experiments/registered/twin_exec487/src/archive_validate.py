from pathlib import Path
import json,sys,numpy as np,ctypes as ct
import native as nt
R=nt.R;O=nt.O
base=R.parent/'twin_dl_nov20/package/results';repeat=R/'archive/replayed'
def numerics(a,b):
 if isinstance(a,dict):return max((numerics(v,b[k]) for k,v in a.items()),default=0.)
 if isinstance(a,list):return max((numerics(x,y) for x,y in zip(a,b)),default=0.)
 if isinstance(a,(float,int)):return float(abs(a-b))
 return 0 if a==b else np.inf
def main():
 out={}
 for name in ('plant','pulse','acquire','neural','archive_counts'):
    x=json.load(open(base/(name+'.json')));y=json.load(open(repeat/(name+'.json')));out[name]=numerics(x,y)
 a=np.load(base/'factual_predictions.npz');b=np.load(repeat/'factual_predictions.npz');out['factual_prediction_max_diff']=float(abs(a['pred']-b['pred']).max())
 nt.lib();nt.tables(0);af=nt.fp;ai=nt.ip;i=ct.c_int
 lib=ct.CDLL(str(repeat/'plant.so'));f=lib.replay_sensitivity;f.argtypes=[af,i,af,i,af,i,i,i,ct.c_double,ai,i];f.restype=None
 diff=0;tested=0
 for eq in ['N','S']:
    src=np.load(R.parent/f'twin_dl_nov20/package/data/fleet_test{eq}.npz');dat={k:src[k] for k in src}
    for n in np.random.default_rng(16081).choice(len(dat['day']),64,replace=False):
        for law in range(4):
            for budget in (0,1,4):
                day=dat['day'][n];par=dat['base_par'][n] if budget else dat['fixed_par'][n];start=dat['start'][n];a=np.empty(14);l=np.zeros(6,'i');rule=2 if budget else 0
                f(day,8,par,1,a,start,rule,budget,.075,l,law)
                b,b0=nt.run(day,par,start,0,0,0,48,3,1.,n,rule,budget,.075,law)
                diff=max(diff,float(np.max(abs(a-b))),float(np.max(abs(l-b0))));tested+=1
 out['legacy_kernel_cases']=tested;out['legacy_kernel_max_abs_diff']=diff
 (O/'archive_reproduction.json').write_text(json.dumps(out,indent=2));print(out)
if __name__=='__main__':main()
