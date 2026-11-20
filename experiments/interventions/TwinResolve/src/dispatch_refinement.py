import ctypes,subprocess,json,sys,multiprocessing as mp,itertools
from pathlib import Path
import numpy as np,pandas as pd
from setup_kernel import ROOT,OLD
import reserve,simulate
from simulate import bank,score
from score import ci
import control
NS=145180721; GRIDS=[(d,f,c) for d in [1.,.85,.72] for f in [0,1,2,4] for c in ([9] if f==0 else [9,18,36])]
def build():
    s=(ROOT/'src/dispatch_study.cpp').read_text()
    def change(a,b):
        nonlocal s
        assert s.count(a)==1,a;s=s.replace(a,b)
    change('Outcome plan(const Job*j,int n,int t){','Outcome plan(const Job*j,int n,int t,int flex=0){')
    change('}return best;','''}if(flex){Outcome alt=flow(j,n,g,ng,min(FeederCap,lo+flex));
        if(alt.amount!=best.amount || alt.cost!=best.cost)std::abort();return alt;}return best;''')
    change('const double*u=pars+11*a;','const double*u=pars+13*a;')
    change('Outcome choice=plan(js,nj,t);','Outcome choice=plan(js,nj,t,price(t)<=u[12]?int(u[11]):0);')
    source=ROOT/'src/dispatch_tie.cpp';source.write_text('#include <cstdlib>\n'+s)
    subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared',str(source),'-o',str(ROOT/'cache/tie.so')],check=True)
def init3(cal):
    simulate.init(cal);lib=ctypes.CDLL(str(ROOT/'cache/tie.so'));lib.replay_study.argtypes=simulate.lib.replay_study.argtypes;lib.replay_study.restype=None;simulate.lib=lib
def work(task):
    part,g,params,meta=task;code,n,k=reserve.SETS[part];res=[]
    for j in range(8):
        case=[]
        for t,jt,ut in params[j]:
            for ratio,flex,tariff in GRIDS:
                case.append([t[0]+np.log(ratio),*t[1:],1,0,0,*t[:2],0,flex,tariff])
            for v in [jt,ut]:case.append([*v,0,0,0,*v[:2],0,0,9])
        params2,idx=np.unique(np.round(case,10),axis=0,return_inverse=True);total=0
        for f in range(k):
            r=np.random.default_rng([NS,code,g,j,1,f]);rows=bank.fleet(r,*meta[j],part=='stress');o=score(rows,params2,r.integers(7));assert o[:,4].max()==0
            total+=o[idx,:5].reshape(3,len(GRIDS)+2,5).mean(0)
        res.append(total/k)
    return g,np.mean(res,axis=0)
def gen(part,cal,models,lam):
    init3(cal);reserve.NS=NS;P,X,m=reserve.histories(part);n=len(X);g=np.arange(n)[:,None];j=np.arange(8)[None,:];ss=[]
    for model in models:
        _,v,a=control.view_and_action(model,X,lam);both=np.choose(a,[0,4,4,3]);ss.append(np.stack([P[g,j,v,1,a],P[g,j,v,1,both],P[:,:,0,1,4]],axis=2))
    ps=np.stack(ss,axis=2)
    with mp.get_context('fork').Pool(3,initializer=init3,initargs=(cal,)) as pool:out=sorted(pool.imap_unordered(work,[(part,i,ps[i],m[i]) for i in range(n)]))
    z=np.stack([y for _,y in out]);np.savez_compressed(ROOT/'inputs'/f'tie_{part}.npz',scores=z);return z
def main(cal):
    build();old=control.read('train',OLD/'banks');models=[control.train(old,s) for s in control.SEEDS];lam=json.loads((OLD/'outputs/controller_lock.json').read_text())['lam']
    t=gen('tune',cal,models,lam);refs={'v2_selective':0,'matched_joint':-2,'uniform':-1};quality=[]
    for i,arm in enumerate(GRIDS):
        gain=min(np.mean(t[:,j,0]-t[:,i,0]) for j in refs.values());cost=max(ci(t[:,i,1]-t[:,j,1])[-1] for j in refs.values());quality.append([i,gain,cost])
    allowed=[r for r in quality if r[-1]<=.017];win=max(allowed,key=lambda r:r[1])[0] if allowed else 0
    (ROOT/'locks/tie_winner.json').write_text(json.dumps(dict(index=win,grid=GRIDS[win],tune=quality),indent=2));rows=[]
    for part in ['confirm','stress']:
        y=gen(part,cal,models,lam)
        for i,arm in enumerate(GRIDS):
            for ref,j in refs.items():
                a,b=y[:,i],y[:,j];u=ci(b[:,0]-a[:,0]);c=ci(a[:,1]-b[:,1]);pk=ci(a[:,3]-b[:,3]);rows.append([part,i,i==win,*arm,ref,*u,100*u[0]/b[:,0].mean(),*c,a[:,0].mean(),b[:,0].mean(),a[:,4].max(),a[:,2].mean()-b[:,2].mean(),*pk,u[0]>=.10 and u[1]>0 and c[-1]<=.02 and a[:,4].max()==0])
    pd.DataFrame(rows,columns='split index locked duration_ratio flex cutoff reference gain lo hi pct cost_add cost_lo cost_hi unmet baseline_unmet violations met_fraction_change peak_add_kW peak_lo peak_hi pass_gate'.split()).to_csv(ROOT/'results/dispatch_grid.csv',index=False)
if __name__=='__main__':main(sys.argv[1])
