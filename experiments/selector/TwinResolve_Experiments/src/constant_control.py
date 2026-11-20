"""Third independent confirmation with tuned constant and frequency-preserving permutation controls."""
import sys,json,multiprocessing as mp
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.ensemble import ExtraTreesRegressor
import expanded_repair as e
from common import interval
work=e.work;out=e.out;names=e.names;cfg=json.loads((out/'expanded_lock.json').read_text())
def case_out(y,a):
    return np.stack([y[np.arange(len(y))[:,None],np.arange(8)[None,:],v].mean(1) for v in a]).mean(0)
def main():
    train=np.load(work/'expanded_train.npz');dev=np.load(work/'expanded_dev.npz')['y'];cal=np.load(work/'expanded_cal.npz')['y']
    rows=[]
    for i,name in enumerate(names):
        dv=(dev[:,:,0,0]-dev[:,:,i,0]).mean();hi=interval((cal[:,:,i,1]-cal[:,:,0,1]).mean(1))[2]
        rows.append((i,name,dv,hi))
    const=max([r for r in rows if r[3]<=.02],key=lambda z:z[2])
    pd.DataFrame(rows,columns=['index','action','gain_dev','cost_hi_cal']).to_csv(out/'constant_controls_dev.csv',index=False)
    (out/'constant_control_lock.json').write_text(json.dumps({'fixed_index':const[0],'fixed_action':const[1],'namespace':7206143,'old_lambdas':cfg['lambdas']}))
    tr=train['y'];x=train['x'];delta=tr[:,:,0,None,:2]-tr[...,:2];models=[]
    for s in e.SEEDS:
        g=np.random.default_rng(s).choice(len(x),len(x),replace=True)
        models.append(ExtraTreesRegressor(n_estimators=56,min_samples_leaf=18,max_features=.85,random_state=s,n_jobs=1).fit(x[g].reshape(-1,x.shape[-1]),delta[g].reshape(-1,2*len(names))))
    res=[];raw=[]
    ready=all((work/('constant_'+s+'.npz')).is_file() for s in ('test','stress'))
    with (nullcontext(None) if ready else mp.get_context('fork').Pool(2,initializer=e.bank.init,initargs=(str(e.sample),))) as pool:
        for split,n in [('test',128),('stress',32)]:
            path=work/('constant_'+split+'.npz')
            if not path.exists():
                v=sorted(pool.imap_unordered(e.one,[(split,g,7206143) for g in range(n)]))
                np.savez_compressed(path,x=np.stack([t[1] for t in v]),y=np.stack([t[2] for t in v]),first=np.stack([t[3] for t in v]))
            d=np.load(path);y=d['y'];pred=e.pred(models,d);tab={'joint_base':y[:,:,0].mean(1),'best_constant':y[:,:,const[0]].mean(1)}
            for menu in ['joint_strength','original_route','fixed_scale','all']:
                lam=cfg['lambdas'][menu];tab[menu],actions=e.evaluate(pred,d,e.masks[menu] if lam is not None else [0],lam or 0)
                if menu=='all':
                    alternatives=[case_out(y,np.roll(actions,k,axis=-1)) for k in range(1,8)]
                    tab['rotation_nonzero']=np.mean(alternatives,axis=0)
                    tab['random_assignment']=np.mean([tab['all']]+alternatives,axis=0)
            for name,vals in tab.items():
                for i,v in enumerate(vals):raw.append((split,name,i,*v))
            for method,base in [('all','best_constant'),('all','random_assignment'),('all','rotation_nonzero'),('best_constant','joint_base'),('all','joint_base'),('all','fixed_scale'),('fixed_scale','joint_strength'),('all','joint_strength')]:
                m=tab[method];b=tab[base];dif=b-m;res.append((split,method,base,b[:,0].mean(),m[:,0].mean(),*interval(dif[:,0]),*interval(-dif[:,1]),m[:,4].max()))
    pd.DataFrame(raw,columns='split policy panel unmet cost met peak violations solves'.split()).to_csv(out/'constant_control_panels.csv.gz',index=False)
    pd.DataFrame(res,columns='split policy baseline baseline_unmet unmet gain lo hi cost_add cost_lo cost_hi max_violation'.split()).to_csv(out/'constant_control_effects.csv',index=False)
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
