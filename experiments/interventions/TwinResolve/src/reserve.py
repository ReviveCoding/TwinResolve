import ctypes,sys,json,subprocess,itertools,multiprocessing as mp
import numpy as np,pandas as pd
from setup_kernel import ROOT,OLD
from simulate import bank,score,init
import simulate,control
from score import ci
NS=88176043;SETS={'tune':(0,48,8),'confirm':(1,128,12),'stress':(2,48,8)}
GRIDS=[(1.,1.,0)]+[(d,e,g) for d,e,g in itertools.product([1.,.93,.85,.72],[1.,1.04,1.10,1.18],[0,1,2]) if (d,e)!=(1.,1.)]
def init2(cal):
    init(cal);lib=ctypes.CDLL(str(ROOT/'cache/reserve.so'));lib.replay_study.argtypes=simulate.lib.replay_study.argtypes;lib.replay_study.restype=None;simulate.lib=lib
def histories(part):
    code,n,k=SETS[part];P=[];X=[];M=[]
    for g in range(n):
        pp=[];xx=[];mm=[]
        for j in range(8):
            rng=np.random.default_rng([NS,code,g,j,0]);opt=bank.ID if part=='tune' else bank.REF;h,p=opt[(8*g+j)%len(opt)];sh,sp=rng.integers(1,4,2);reg=(g+j)%3
            hist=[bank.fleet(rng,h,p,sh,sp,reg,part=='stress') for _ in range(7)]
            x,pa,_=bank.signals(rng,hist,part=='stress');pp.append(pa);xx.append(x);mm.append((h,p,sh,sp,reg))
        P.append(pp);X.append(xx);M.append(mm)
    return np.array(P),np.array(X),np.array(M)
def work(task):
    part,g,params,meta=task;code,n,k=SETS[part];res=[]
    for j in range(8):
        case=[]
        for s,(t,jt,ut) in enumerate(params[j]):
            specs=[]
            for dt,de,gate in GRIDS:
                specs.append([t[0]+np.log(dt),t[1]+np.log(de),*t[2:],gate,0,0,*t[:2],0])
            for v in [jt,ut]:specs.append([*v,0,0,0,*v[:2],0])
            case.extend(specs)
        case,idx=np.unique(np.round(case,10),axis=0,return_inverse=True);total=0
        for f in range(k):
            r=np.random.default_rng([NS,code,g,j,1,f]);rows=bank.fleet(r,*meta[j],part=='stress');o=score(rows,case,r.integers(7));assert np.max(o[:,4])==0
            total+=o[idx,:5].reshape(3,len(GRIDS)+2,5).mean(0)
        res.append(total/k)
    return g,np.mean(res,axis=0)
def generate(part,cal,models,lam):
    init2(cal);P,X,m=histories(part);n=len(X);g=np.arange(n)[:,None];j=np.arange(8)[None,:]
    par=[]
    for model in models:
        _,v,a=control.view_and_action(model,X,lam);jnt=np.choose(a,[0,4,4,3]);par.append(np.stack([P[g,j,v,1,a],P[g,j,v,1,jnt],P[:,:,0,1,4]],axis=2))
    ps=np.stack(par,axis=2)
    with mp.get_context('fork').Pool(4,initializer=init2,initargs=(cal,)) as pool:res=sorted(pool.imap_unordered(work,[(part,i,ps[i],m[i]) for i in range(n)]))
    z=np.stack([y for _,y in res]);np.savez_compressed(ROOT/'inputs'/('reserve_'+part+'.npz'),scores=z);return z
def main():
    import argparse
    a=argparse.ArgumentParser();a.add_argument('--cal',required=True);arg=a.parse_args()
    src=(ROOT/'src/dispatch_study.cpp').read_text();orig='bool enable=u[5]<0.5 || intensity>=.55;';assert src.count(orig)==1
    target=ROOT/'src/reserve_kernel.cpp';target.write_text(src.replace(orig,'bool enable=u[5]<.5 || (u[5]<1.5 ? intensity>=.55 : price(t)<=18);'))
    subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(target),'-o',str(ROOT/'cache/reserve.so')],check=True)
    old=control.read('train',OLD/'banks');mods=[control.train(old,s) for s in control.SEEDS];lam=json.loads((OLD/'outputs/controller_lock.json').read_text())['lam']
    tune=generate('tune',arg.cal,mods,lam);scores=[]
    for i,arm in enumerate(GRIDS):
        du=ci(tune[:,0,0]-tune[:,i,0]);dc=ci(tune[:,i,1]-tune[:,0,1]);scores.append((i,*du,*dc))
    best=max([e for e in scores if e[-1]<=.017],key=lambda e:e[1])[0]
    (ROOT/'locks/reserve_winner.json').write_text(json.dumps(dict(index=best,grid=GRIDS[best],tune_scores=scores),indent=2))
    output=[]
    for part in ['confirm','stress']:
        y=generate(part,arg.cal,mods,lam)
        for i,arm in enumerate(GRIDS):
            for rn,ri in [('v2_selective',0),('matched_joint',-2),('uniform',-1)]:
                a,b=y[:,i],y[:,ri];du=ci(b[:,0]-a[:,0]);dc=ci(a[:,1]-b[:,1]);output.append([part,i,i==best,*arm,rn,*du,du[0]/b[:,0].mean()*100,*dc,float(a[:,0].mean()),float(b[:,0].mean()),np.max(a[:,4]),a[:,2].mean()-b[:,2].mean(),du[0]>=.1 and du[1]>0 and dc[-1]<=.02 and np.max(a[:,4])==0])
    pd.DataFrame(output,columns='split index locked duration_ratio demand_ratio gate reference gain lo hi pct cost_add cost_lo cost_hi unmet baseline_unmet violations met_fraction_change pass_gate'.split()).to_csv(ROOT/'results/reserve_grid.csv',index=False)
if __name__=='__main__':main()
