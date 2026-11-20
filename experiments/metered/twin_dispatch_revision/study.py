"""Fit decision rule on old panels, lock once, then score untouched new panels."""
import json, hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from native import HERE,BASE,compile_kernels,init,one
from itertools import product

REF=['v2_4h','matched_4h','uniform_4h','neutral_6h','tariff_6h','mix','sLLF']
MET=['unmet','cost','service','tail','harm_share','violation']
ARMS=[('expand',c,m,p) for c,m,p in product([0,2,8],[0,2,8],[0,2,4,6,8])]
ARMS += [('sllf',0,m,p) for m,p in product([2,4,6,8],[0,2,4,5,6,8])]
def label(a): return '_'.join(map(str,a))
def measure(split,old,arms):
    z=np.load((BASE/'data' if old else HERE)/f'{split}_worlds.npz')
    meta=z['meta']; ids=np.where(meta[:,0]<16)[0] if old else np.arange(len(meta))
    args=((f,t,d,int(m[4]),arms) for f,t,d,m in zip(z['fleets'][ids],z['theta'][ids],z['dow'][ids],meta[ids]))
    with ProcessPoolExecutor(max_workers=4,initializer=init) as pool:
        o=np.stack(list(pool.map(one,args,chunksize=10)))
    assert np.isfinite(o).all() and np.all(o[:,:,3]==0)
    names=REF+list(map(label,arms))
    for name,comparison in [('expand_0_0_8','mix'),('sllf_0_8_5','sLLF')]:
        if name in names:np.testing.assert_allclose(o[:,names.index(name)],o[:,names.index(comparison)],atol=1e-8)
    if old:
        with np.load(BASE/'data'/f'{split}_tree.npz') as arch:
            np.testing.assert_allclose(o[:,:7],arch['controls'][ids][:,[0,1,2,3,4,5,8]],atol=1e-5,rtol=1e-6)
    panel,ctx=meta[ids,:2].T
    res=[]
    for h in np.unique(panel):
        ind=panel==h;diff=o[ind,:,4:]-o[ind,0:1,4:];tails=[]
        for j in np.unique(ctx[ind]):
            v=np.maximum(0,-diff[ctx[ind]==j]).transpose(1,0,2).reshape(len(names),-1)
            k=int(np.ceil(v.shape[-1]*.1)); tails.append(np.sort(v,axis=-1)[:,-k:].mean(-1))
        res.append(np.column_stack([o[ind,:,:3].mean(0),np.mean(tails,0),(diff<-.1).mean((0,2)),o[ind,:,3].max(0)]))
    pan=np.stack(res)
    tag=('tune_' if old else 'new_')+split
    np.savez_compressed(HERE/(tag+'.npz'),panels=pan,names=names,meta=meta[ids],outcomes=o)
    w=np.random.default_rng(326015).multinomial(len(pan),np.full(len(pan),1/len(pan)),size=10000)/len(pan)
    means=pan.mean(0); rows=[]
    for a,name in enumerate(names[len(REF):],len(REF)):
        for b,base in enumerate(REF):
            v=pan[:,a]-pan[:,b]; lo,hi=np.quantile(w@v,[.025,.975],axis=0)
            for k,metric in enumerate(MET):
                rows.append([tag,name,base,metric,means[b,k],means[a,k],v.mean(0)[k],lo[k],hi[k]])
    tbl=pd.DataFrame(rows,columns=['split','model','reference','metric','base','candidate','delta','lo','hi'])
    tbl.to_csv(HERE/(tag+'.csv'),index=False)
    print(tag,len(o),'days',len(arms),'arms',flush=True)
    return tbl

def select(tables):
    rows=[]
    for a in ARMS:
        worst_cost=-100; loss=[]; violations=[]
        for t in tables:
            z=t[t.model==label(a)].set_index(['reference','metric'])
            cost=max(z.loc[(r,'cost'),'hi'] for r in ['v2_4h','matched_4h','uniform_4h','mix'])
            worst_cost=max(worst_cost,cost)
            loss.append(z.loc[('mix','unmet'),'delta'])
            guard=max(0.,z.loc[('mix','tail'),'hi']/.15,
                 (-.0015-z.loc[('v2_4h','service'),'lo'])/.01,
                 (z.loc[('v2_4h','harm_share'),'hi']-.18)/.02)
            violations.append(guard)
        rows.append(dict(model=label(a),family=a[0],cost_bound=worst_cost,guard=max(violations),worst_gap=max(loss)))
    r=pd.DataFrame(rows)
    r['cost_excess']=np.maximum(0,r.cost_bound-.02)
    r.to_csv(HERE/'selection.csv',index=False)
    names=[]
    for family in r.family.drop_duplicates():
        g=r[r.family==family]
        for rank in [['cost_excess','guard','worst_gap'],['cost_excess','worst_gap','guard']]:
            names.append(g.sort_values(rank+['model']).iloc[0].model)
    return names

if __name__=='__main__':
    compile_kernels()
    tables=[measure(s,True,ARMS) for s in ('confirmation','stress')]
    chosen=select(tables)
    lock={'policy':chosen[0],'energy_at_budget':chosen[1],'sllf_all_gates':chosen[2],'sllf_energy_at_budget':chosen[3],
          'new_namespace':477026381,'new_panel_counts':[48,40],'tuning_panels_each':16,
          'candidates':len(ARMS),'source_sha256':hashlib.sha256((HERE/'expanded.hpp').read_bytes()).hexdigest()}
    (HERE/'locked.json').write_text(json.dumps(lock,indent=2))
    print('lock',chosen,flush=True)
    arms=[a for a in ARMS if label(a) in chosen+['expand_0_0_8','sllf_0_8_5']]
    for s in ['confirmation','stress']: measure(s,False,arms)
