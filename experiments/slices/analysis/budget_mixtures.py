"""Explore whole-panel randomized alternatives under a common budget with disjoint selection and scoring."""
from pathlib import Path
import argparse, itertools, json, sys
import numpy as np
import pandas as pd
from scipy.stats import norm
def get_rr(root, work, r):
    pp=work/f'rr_{r}.npy'
    if pp.exists():return np.load(pp)
    sys.path.insert(0,str(root.resolve()/'src'))
    import native as nt
    nt.lib();nt.tables(r)
    z=np.load(root/'data'/f'cohort_3_{r}.npz');ds=z['day'];st=z['start'];n=len(ds)
    v=np.empty((n,8,2,8),'f');par=np.array([0.,0.,0.,0.,float(r)])
    for p in range(n):
        for j in range(8):
            for k in (0,1):
                x,_=nt.run(ds[p,j,k],par,st[p,j,k],1,0,0,72,1,1.,(p*8+j)*2+k+r*530739,0,0,.075,0)
                v[p,j,k]=x[6:]
    v=v.reshape(n,128);ref=np.load(root/'results/panel'/f'3_{r}_legacy_RR.npz')['panels'][:,0]
    assert abs(ref-v.mean(1,dtype='d')).max()<1.e-5
    np.save(pp,v);return v
def get_uniform(root,work,r):
    pp=work/f'uniformJoint_{r}.npy'
    if pp.exists():return np.load(pp)
    sys.path.insert(0,str(root.resolve()/'src'))
    import legacy_timing as lt
    lt.ker.init(); models=lt.br.load_models();z=np.load(root/'data'/f'cohort_3_{r}.npz')
    xs=z['x'];day=z['day'];n=len(xs);v=np.empty((n,8,2,8),'f')
    for p0 in range(0,n,64):
        sub=xs[p0:p0+64]; pars=lt.parameters(sub,r)
        vv,_=lt.br.routes(('confirmation','stress')[r],sub,pars,models)
        coeff=vv[:,:,:,lt.br.MODES.index('uniform')]
        for ii in range(len(sub)):
            p=p0+ii
            for j in range(8):
                allp=np.stack([lt.ker.spec(seed,'n4') for seed in coeff[ii,j]])
                un,rev=np.unique(allp.round(10),axis=0,return_inverse=True)
                for k in (0,1):
                    d=day[p,j,k]
                    z0=lt.ker.score(d,un,(p*16+j*2+k)%7,4)[rev]
                    gaps=np.maximum(0.,d[None,:,3]-z0[:,8:16])
                    assert abs(gaps.mean(1)-z0[:,0]).max()<1.e-7
                    v[p,j,k]=gaps.mean(0)
    v=v.reshape(n,128);ref=np.load(root/'results/panel'/f'3_{r}_legacy_uniformJoint.npz')['panels'][:,0]
    assert abs(ref-v.mean(1,dtype='d')).max()<1.e-5
    np.save(pp,v);return v

def main(root,work,out):
    p=root/'results/panel'; names=['costmix','RR','H0735','frozen4','tariff6h','uniformJoint','sameInfoJoint','old4h','P0M','P1M','P0T','P1T','sLLFgrid','LLF','EDF','neutral6h','mix50','frozen1','select38']
    nm=names+['FULLintegrated'];data=[];select=[];V=[];summary=[]
    for r in (0,1):
        arrays=[]
        for n in nm:
            if n=='select38':
                arr=np.mean([np.load(p/f'3_{r}_legacy_select38_{i}.npz')['panels'] for i in range(3)],axis=0)
            else:arr=np.load(p/f'3_{r}_legacy_{n}.npz')['panels']
            arrays.append(arr[:,:4])
        vv=np.stack(arrays,axis=1);rng=np.random.default_rng(288600+r)
        select.append(rng.permutation(len(vv))[:int(.6*len(vv))]);data.append(vv)
    h=nm.index('H0735');f=nm.index('FULLintegrated')
    for tar in ['H_plus_0.020','H_plus_0.015','match_FULL']:
        av=[z[i].mean(0) for z,i in zip(data,select)]
        budget=[z[f,1] if tar=='match_FULL' else z[h,1]+float(tar.rsplit('_',1)[1]) for z in av]
        candidates=[]
        for i,j in itertools.combinations_with_replacement(range(len(names)),2):
            lo,hi=0.,1.
            for z,cap in zip(av,budget):
                d=z[j,1]-z[i,1]
                if abs(d)<1.e-15:
                    if z[i,1]>cap:hi=-1.
                elif d>0:hi=min(hi,(cap-z[i,1])/d)
                else:lo=max(lo,(cap-z[i,1])/d)
            if lo<=hi:
                for w in [lo,hi]:
                    loss=np.mean([(1-w)*z[i,0]+w*z[j,0] for z in av])
                    candidates.append((loss,i,j,w))
        _,i,j,w=min(candidates)
        for r,(x,sel) in enumerate(zip(data,select)):
            ho=np.setdiff1d(np.arange(len(x)),sel);val=(1-w)*x[ho,i]+w*x[ho,j]
            for n in ['H0735','FULLintegrated','costmix','old4h']:
                a=nm.index(n);cmp=x[ho,a];delta=cmp[:,0]-val[:,0];co=val[:,1]-cmp[:,1];me=delta.mean();m=co.mean();se=delta.std(ddof=1)/np.sqrt(len(delta));ce=co.std(ddof=1)/np.sqrt(len(delta))
                summary.append(dict(design_budget=tar,regime=['normal','stress'][r],policy_A=names[i],policy_B=names[j],probability_B=w,selection_panels=len(sel),eval_panels=len(ho),reference=n,unmet=val[:,0].mean(),expected_cost=val[:,1].mean(),gain=me,gain_lo=me-1.96*se,gain_hi=me+1.96*se,cost_difference=m,cost_lo=m-1.96*ce,cost_hi=m+1.96*ce,service_gain_pp=100*(val[:,2]-cmp[:,2]).mean(),peak_delta_kW=(val[:,3]-cmp[:,3]).mean()))
    df=pd.DataFrame(summary)
    meta=json.loads((work/'vehicle_manifest.json').read_text())
    for r,reg in enumerate(['normal','stress']):
        sel=select[r];ho=np.setdiff1d(np.arange(len(data[r])),sel); arr=np.concatenate([np.load(f)['v'] for f in sorted(work.glob(f'r{r}_p*.npz'))],axis=0)
        def u(n):return arr[:,:,:,meta['models'].index(n),:].reshape(len(arr),128)
        old=u('old4h').astype('d');frozen={'H0735':np.load(root/'cache'/f'3_{r}_legacy_H0735.npy').reshape(len(arr),128),'RR':get_rr(root,work,r),'uniformJoint':get_uniform(root,work,r)}
        for name in set(df.policy_A)|set(df.policy_B):
            if name in meta['models']:frozen[name]=u(name)
        for tar,gr in df[df.regime==reg].groupby('design_budget'):
            o=gr.iloc[0];keys=o.policy_A,o.policy_B
            if not all(k in frozen for k in keys):continue
            harm=sum(prob * ((frozen[k].astype('d')-old)[ho]>.1).mean(axis=1) for k,prob in zip(keys,(1-o.probability_B,o.probability_B)))
            si=harm.std(ddof=1)/np.sqrt(len(harm))
            for col,val in [('expected_harm_rate_vs_old4h',harm.mean()),('harm_lo',harm.mean()-1.96*si),('harm_hi',harm.mean()+1.96*si)]:
                df.loc[gr.index,col]=val
    df.to_csv(out/'whole_panel_budget_mixture.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--work',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.project,a.work,a.out)
