"""Independent matched per-vehicle outcomes under the final candidate and three controls."""
import json,multiprocessing as mp,sys
import numpy as np,pandas as pd
import continuity,simulate,reserve
from simulate import bank,score
from setup_kernel import ROOT,OLD
from score import ci
import control
NS=91028671;N=64;F=12
def work(task):
    g,params,meta=task;sy=[];sz=[]
    for j in range(8):
        specs=[]
        for t,jt,ut in params[j]:
            specs.extend([[*t,1,0,0,*t[:2],0,.40,.94,1.35,0],*[ [*v,0,0,0,*v[:2],0,1,1,1,0] for v in [t,jt,ut]]])
        array,idx=np.unique(np.round(specs,10),axis=0,return_inverse=True)
        for f in range(F):
            rng=np.random.default_rng([NS,1,g,j,1,f]);rows=bank.fleet(rng,*meta[j],False);ans=score(rows,array,rng.integers(7))[idx].reshape(3,4,16)
            assert ans[:,:,4].max()==0
            sy.append(ans[:,:,8:]);sz.append(rows[:,3])
    energy=np.asarray(sy);demand=np.asarray(sz)[:,None,None,:];gap=demand-energy
    out=[]
    for ref in [1,2,3]:
        e0,e1=energy[:,:,ref],energy[:,:,0];D=demand[:,:,0];z0,z1=gap[:,:,ref],gap[:,:,0];dr=e1-e0
        def cvar(z):
            draws=z.transpose(1,0,2).reshape(3,-1);n=draws.shape[1];j=int(.90*n);return np.partition(draws,j,axis=1)[:,j:].mean()
        low=np.minimum(.8*D,e1)-np.minimum(.8*D,e0);high=np.minimum(1.2*D,e1)-np.minimum(1.2*D,e0)
        vals=[dr.mean(),np.maximum(dr,0).mean(),np.maximum(-dr,0).mean(),(dr>.1).mean(),(dr<-.1).mean(),(z0.max(-1)-z1.max(-1)).mean(),cvar(z0)-cvar(z1),np.minimum(low,high).mean(),np.maximum(low,high).mean()]
        assert abs(vals[0]-(vals[1]-vals[2]))<1e-8
        out.append(vals)
    return g,np.asarray(out)
def main(cal):
    continuity.init(cal);reserve.NS=NS;reserve.SETS['tail']=(1,N,F)
    P,X,meta=reserve.histories('tail');g=np.arange(N)[:,None];j=np.arange(8)[None,:];vectors=[]
    train=control.read('train',OLD/'banks');lam=json.loads((OLD/'outputs/controller_lock.json').read_text())['lam']
    for seed in control.SEEDS:
        _,v,a=control.view_and_action(control.train(train,seed),X,lam);joint=np.choose(a,[0,4,4,3])
        vectors.append(np.stack([P[g,j,v,1,a],P[g,j,v,1,joint],P[:,:,0,1,4]],axis=2))
    ps=np.stack(vectors,axis=2)
    with mp.get_context('fork').Pool(3,initializer=continuity.init,initargs=(cal,)) as pool:
        items=sorted(pool.imap_unordered(work,[(i,ps[i],meta[i]) for i in range(N)]))
    data=np.stack([z for _,z in items]);np.savez_compressed(ROOT/'inputs/tail.npz',panels=data)
    vals=[]
    for j,base in enumerate(['v2_selective','matched_joint','uniform']):
        for k,name in enumerate(['gain','recovered','displaced','improved_share_over_0.1','worsened_share_over_0.1','worst_vehicle_gain','within_panel_upper10pct_gain','shared_demand_lower','shared_demand_upper']):
            vals.append([base,name,*ci(data[:,j,k])])
    pd.DataFrame(vals,columns='reference metric estimate lo hi'.split()).to_csv(ROOT/'results/final_vehicle_tails.csv',index=False)
if __name__=='__main__':main(sys.argv[1])
