"""Crossed information, allocation and routing with identifiable comparator contrasts."""
import argparse,itertools,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits
p=argparse.ArgumentParser();p.add_argument('upstream',type=Path);p.add_argument('fresh',type=Path);p.add_argument('vehicles',type=Path);p.add_argument('out',type=Path)
args=p.parse_args();sys.path.insert(0,str(args.upstream/'src'))
import control
from original_experiment import oracle
from common import interval
OUT=args.out;OUT.mkdir(exist_ok=True,parents=True)
SEEDS=(17,43,97);FACT=list(itertools.product(range(2),repeat=3))
def label(q,a,r):return f'Q{q}A{a}R{r}'
def loadbank(file):
    with np.load(file) as z:return {k:z[k] for k in z.files}
def dp(values,budget):
    n=len(values); score=np.full((n,budget+1),-np.inf);score[:,0]=0
    picks=[];idx=np.arange(n)
    for j in range(8):
        new=np.full_like(score,-np.inf);choice=np.zeros(score.shape,dtype=int)
        for k in range(3):
            if k>budget:continue
            offer=score[:,:budget+1-k]+values[:,j,k,None]
            better=offer>new[:,k:]+1e-12
            np.copyto(new[:,k:],offer,where=better);np.copyto(choice[:,k:],k,where=better)
        score=new;picks.append(choice)
    b=np.full(n,budget);out=np.zeros((n,8),int)
    for j in reversed(range(8)):out[:,j]=picks[j][idx,b];b-=out[:,j]
    assert (out.sum(1)==budget).all()
    return out
def forest(seed):
    return ExtraTreesRegressor(n_estimators=48,min_samples_leaf=20,max_features=.85,random_state=seed,n_jobs=1)
def fit(train,details,s):
    x=train['x'];n=len(x);group=np.random.default_rng(s).choice(n,n,replace=True)
    legacy=control.train(train,s)
    y=train['y'][:,:,:,1,:,0];gain=y[:,:,0,0,None,None]-y
    joint=[];hurdle=[]
    for v in range(3):
        xx=x[group,:,v].reshape(-1,x.shape[-1]);g=gain[group,:,v]
        joint.append(forest(s+11+v).fit(xx,g[:,:,[0,4,3]].reshape(-1,3)))
        sv=details[group,:,v].reshape(-1,7,3);models=[]
        for arm in (1,2):
            prob,pos,neg=sv[:,arm].T
            modelp=forest(s+31+v).fit(xx,prob)
            ok=prob>0
            modelmag=forest(s+51+v).fit(xx[ok],((pos[ok]-neg[ok])/prob[ok]),sample_weight=prob[ok])
            models.append((modelp,modelmag))
        hurdle.append(models)
    return legacy,joint,hurdle
def predictions(model,x):
    legacy,joint,hurdle=model;n=len(x);direct=[];bud=[];two=[]
    for v in range(3):
        f=x[:,:,v].reshape(-1,x.shape[-1])
        direct.append(legacy[0][v].predict(f).reshape(n,8,4,2)[...,0])
        bud.append(joint[v].predict(f).reshape(n,8,3))
        two.append(np.stack([p.predict(f)*m.predict(f) for p,m in hurdle[v]],axis=-1).reshape(n,8,2))
    pre=legacy[1][0.].predict(x[:,:,0].reshape(-1,x.shape[-1])).reshape(n,8,2)
    return np.stack(direct,2),np.stack(bud,2),np.stack(two,2),pre
def actions(pred,qtype,alloc,route,Q=4,B=8,late=0.):
    d,w,h,pre=pred;n=len(d);ii=np.arange(8)[None,:];gp=np.arange(n)[:,None]
    q=np.zeros((n,8),int)
    fixed=[0,2,4,6,1,3,5,7]
    if qtype=='learn':
        ix=np.argsort(-pre.max(-1),axis=1,kind='stable')[:,:Q];q[gp,ix]=(1+pre.argmax(-1))[gp,ix]
    elif qtype!='none':
        ix=np.array(fixed[:Q]);q[:,ix]=1 if qtype=='H' else 2 if qtype=='P' else np.where(np.isin(ix,[0,2,1,3]),1,2)
    seen=q.copy()
    # Same delivery mask for all policies; no future-day or oracle field used.
    if late:seen[np.random.default_rng(83162).random(q.shape)<late]=0
    if alloc:blocks=dp(w[gp,ii,seen],B)
    else:
        blocks=np.full((n,8),B//8,int);blocks[:,:B%8]+=1
    jact=np.choose(blocks,[0,4,3])
    if route=='joint':arm=jact.copy()
    else:
        val=d[gp,ii,seen][...,1:3]
        if route=='hurdle':val=h[gp,ii,seen]
        hchoice=1+val.argmax(-1)
        arm=np.where(blocks==1,hchoice,jact)
        if route=='robust':
            conservative=(np.minimum(val,d[gp,ii,0][...,1:3]).max(-1)<=w[gp,ii,seen][...,1])
            arm=np.where((blocks==1)&conservative,jact,arm)
        if route=='weak':arm=np.where(blocks==1,arm+4,arm)
    assert (np.count_nonzero(q,axis=1)<=Q).all() and (blocks.sum(1)==B).all()
    return seen,arm,q,blocks
def specifications():
    c={label(q,a,r):('learn' if q else 'fixed',a,'direct' if r else 'joint',4,8,0.,1,0) for q,a,r in FACT}
    for qt in ['none','H','P']:
        for rr in ['joint','direct']:c[qt+'_'+rr]=(qt,1,rr,4,8,0.,1,0)
    for route in ['weak','hurdle','robust']:c[route]=('learn',1,route,4,8,0.,1,0)
    for late in [.25,.5,1.]:c['late'+str(late)]=('learn',1,'direct',4,8,late,1,0)
    for b,q in [(4,2),(16,8)]:
        for r in ['joint','direct']:c[f'budget{b}_{r}']=('learn',1,r,q,b,0.,1,0)
    for r in ['joint','direct']:c['legacy_'+r]=('learn',1,r,4,8,0.,0,0)
    c['deploy_uniform']=('none',0,'joint',0,8,0.,1,0)
    c['no_repair']=('none',0,'joint',0,0,0.,1,0)
    for q,a,r in FACT:c['terminal_'+label(q,a,r)]=('learn' if q else 'fixed',a,'direct' if r else 'joint',4,8,0.,1,1)
    c['terminal_uniform']=('none',0,'joint',0,8,0.,1,1)
    return c
def main():
    tr=loadbank(args.upstream/'banks/train.npz')
    dtr=loadbank(args.vehicles/'train.npz')['stats']; models=[fit(tr,dtr,s) for s in SEEDS]
    panelrows=[];conrows=[];summ=[];inter=[];checks=[];slices=[];tails=[];choices=[];oracles=[]
    labels=specifications()
    for split in ['confirmation','stress']:
        b=loadbank(args.fresh/(split+'.npz'));vh=loadbank(args.vehicles/(split+'.npz'))
        y=b['y'];detail=vh['outcomes'];gaps=vh['gaps'];n=len(y);gp=np.arange(n)[:,None];ii=np.arange(8)[None,:]
        np.testing.assert_allclose(detail[:,:,0],y[:,:,:,1],atol=2e-8,rtol=1e-10)
        data={k:[] for k in labels};allacts={};gdiff={};first={k:[] for k in labels if not k.startswith('terminal')}; case_effect=[]
        for s,model in zip(SEEDS,models):
            pred=predictions(model,b['x']);selected={}
            for name,(qt,al,r,q,bb,late,hd,tm) in labels.items():
                seen,arm,asked,units=actions(pred,qt,al,r,q,bb,late)
                mat=detail[gp,ii,tm,seen,arm] if tm else y[gp,ii,seen,hd,arm]
                data[name].append(mat.mean(1));selected[name]=(seen,arm,mat)
                if name in first:first[name].append(b['first'][gp,ii,seen,hd,arm].mean(1))
                checks.append([split,s,name,np.count_nonzero(asked,axis=1).mean(),(asked==2).sum(1).mean(),units.sum(1).mean(),(asked!=seen).sum(1).mean()])
                if name in ('Q1A1R1','Q1A1R0','Q0A0R0','deploy_uniform','terminal_Q1A1R1'):
                    ind=np.arange(16)[None,None,:]
                    actual=gaps[gp[:,:,None],ii[:,:,None],ind,tm,seen[:,:,None],arm[:,:,None]]
                    gdiff.setdefault(name,[]).append(actual)
                    for i in range(n):
                        for j in range(8):choices.append((split,s,name,i,j,seen[i,j],arm[i,j],units[i,j]))
            sv,sa,actual=selected['Q1A1R1'];_,_,matched=selected['Q1A1R0']
            case_effect.append(matched[...,0]-actual[...,0])
            # Exact conditional oracle at the same view and exact per-case budget. Also an optimistic all-view, all-route budgeted upper bound vs fixed baseline.
            block=np.choose(sa,[0,1,1,2,1,1,1]);legal=y[gp,ii,sv,1,:,0]
            fixed=np.where(block==0,legal[:,:,0],np.where(block==2,legal[:,:,3],np.minimum(legal[:,:,1],legal[:,:,2])))
            oracles.extend((split,s,i,'same_views_blocks_route',v) for i,v in enumerate((matched[:,:,0]-fixed).mean(1)))
        means={k:np.mean(z,axis=0) for k,z in data.items()};one={k:np.mean(z,axis=0) for k,z in first.items()}
        for i in range(n):
            v,a=oracle(y[i,:,:,1,:4,0],8,4);best=y[i,np.arange(8),v,1,a,0].mean()
            oracles.append((split,0,i,'all_views_blocks_vs_fixed',means['deploy_uniform'][i,0]-best))
        ref=np.stack(gdiff['deploy_uniform'])
        for name,zlist in gdiff.items():
            delta=np.stack(zlist)-ref
            # Keep the distribution of individual vehicles and policy seeds, never smooth harm away before its positive part.
            harm=np.maximum(delta,0);avg=harm.mean(); flat=harm.ravel();k=max(1,int(np.ceil(len(flat)*.1)))
            tails.append((split,name,avg,np.partition(flat,-k)[-k:].mean(),np.mean(delta>1e-6),np.mean(delta< -1e-6),np.mean(abs(delta)>1e-6)))
        case=np.mean(case_effect,axis=0)
        for h,p in [(1,2),(2,3),(3,1)]:
            mask=(b['meta'][:,:,0]==h)&(b['meta'][:,:,1]==p);w=mask.sum(1)
            val=np.divide((case*mask).sum(1),w,out=np.zeros(n),where=w>0)
            slices.append([split,h,p,int(mask.sum()),*interval(val,weights=w)])
        for draw,table in [('mean16',means),('first',one)]:
            for name,m in table.items():
                summ.append((split,draw,name,n,*m.mean(0)))
                panelrows.extend((split,draw,name,i,*vv) for i,vv in enumerate(m))
            pairs=[(x,'deploy_uniform') for x in table if x!='deploy_uniform']
            pairs+=[('Q1A1R1','Q1A1R0'),('Q1A1R0','Q0A0R0'),('weak','Q1A1R0'),('hurdle','Q1A1R1'),('robust','Q1A1R1'),('Q1A1R0','Q1A0R0'),('Q1A1R0','Q0A1R0')]
            if draw=='mean16':pairs += [('terminal_Q1A1R1','terminal_Q1A1R0')]+[('terminal_'+label(*f),label(*f)) for f in FACT]
            for a,c in dict.fromkeys(pairs):
                v=table[c]-table[a];conrows.append((split,draw,a,c,*interval(v[:,0]),*interval(-v[:,1]),int(max(table[a][:,4])),v[:,0].mean()/table[c][:,0].mean()*100))
            if draw=='mean16':
                for combo in [(0,),(1,),(2,),(0,1),(0,2),(1,2),(0,1,2)]:
                    eff=-sum(np.prod([2*f[i]-1 for i in combo])*table[label(*f)][:,0] for f in FACT)/2**(3-len(combo))
                    pval=ttest_1samp(eff,0).pvalue
                    inter.append((split,'×'.join('QAR'[i] for i in combo),*interval(eff),pval))
    def csv(vals,names,file):pd.DataFrame(vals,columns=names.split()).to_csv(OUT/file,index=False)
    names='split draw arm panels unmet cost met_fraction peak_kw violations solves'
    csv(summ,names,'arm_means.csv');csv(panelrows,names.replace('panels','panel'),'paired_panels.csv.gz')
    csv(conrows,'split draw arm reference gain ci_lo ci_hi extra_cost cost_lo cost_hi max_viol gain_pct','contrasts.csv')
    csv(tails,'split arm mean_harm worst10_harm harmed_fraction helped_fraction changed_fraction','vehicle_harm.csv')
    csv(checks,'split seed arm queries physics_queries blocks late','budgets.csv');csv(slices,'split behavior physical cases gain lo hi','subgroups.csv')
    csv(choices,'split seed arm panel case view action blocks','choices.csv.gz')
    od=pd.DataFrame(oracles,columns='split seed panel bound gain'.split()).groupby(['split','bound','panel'],as_index=False).gain.mean()
    od.to_csv(OUT/'oracle_panels.csv.gz',index=False)
    csv([(s,b,*interval(z.gain)) for (s,b),z in od.groupby(['split','bound'])],'split bound gain lo hi','oracle.csv')
    it=pd.DataFrame(inter,columns='split effect gain lo hi p'.split());it['holm_p']=1.
    for split,g in it.groupby('split'):
        ix=g.p.fillna(1).sort_values().index;it.loc[ix,'holm_p']=np.minimum(1,np.maximum.accumulate(g.loc[ix].p.fillna(1)*np.arange(len(ix),0,-1)))
    it.to_csv(OUT/'factor_effects.csv',index=False)
    print('evaluated',len(labels),'policy arms',flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
