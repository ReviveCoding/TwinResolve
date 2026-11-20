"""Paired vehicle slices, effect modification, allocation and holdout tree analysis."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.tree import DecisionTreeRegressor

REFS=['H0735','old4h','costmix','frozen4','P0M','P0T','sLLFgrid']
MECH=[('P0M','P0T'),('P1M','P1T'),('P0M','P1M'),('P0T','P1T'),
      ('A_pht_pairedABC_1','A_pht_pairedABC_4'),('A_wall_pairedABC_4','A_pht_pairedABC_4'),
      ('A_pht_direct_4','A_pht_pairedABC_4'),('P1T','FULLintegrated')]
F=['arrival_hour','reported_demand_kWh','reported_dwell_h','other_plugged','same_phase_other','nominal_A','reported_need_over_capacity']
KEY=['all','morning_light','peak_short','small_long']

def enumerate_slices(day):
    n=len(day);a=day[...,0];dep=day[...,1];ph=day[...,10]
    active=(a[..., :,None]>=a[..., None,:])&(a[..., :,None]<dep[...,None,:])
    other=active.sum(-1)-1; same=(active&(ph[..., :,None]==ph[..., None,:])).sum(-1)-1
    hrs=a/12;dwell=day[...,2]/12;rq=day[...,4];cap=day[...,5];ratio=rq/(dwell*cap*.208)
    data=[hrs,rq,dwell,other,same,cap,ratio]
    def bins(x,cuts,labels):
        return np.digitize(x,cuts),labels
    dims={'arrival':bins(hrs,[10,15,16,21],['before10','10to15','15to16','16to21','after21']),
          'request':bins(rq,[12,20],['lt12','12to20','ge20']),
          'dwell':bins(dwell,[4,8],['lt4h','4to8h','ge8h']),
          'other':bins(other,[2,4],['0to1','2to3','ge4']),
          'samephase':bins(same,[1,3],['0','1to2','ge3']),
          'currentcap':bins(cap,[28],['24A','32A']),
          'wiredphase':(ph.astype(int),['phase0','phase1','phase2']),
          'urgency':bins(ratio,[.5,1],['lt0.5','0.5to1','ge1']),
          'actual_stay_over_reported':bins((dep-a)/day[...,2],[.75,1.25],['lt0.75','0.75to1.25','ge1.25']),
          'actual_demand_over_reported':bins(day[...,3]/rq,[.75,1.25],['lt0.75','0.75to1.25','ge1.25']),
          'actual_response_lag':bins(day[...,8],[1,3],['0slots','1to2slots','ge3slots'])}
    masks=[('all','all','entire cohort',np.ones(a.shape,bool))]
    for key,(x,labs) in dims.items():
        for i,lab in enumerate(labs): masks.append((key,lab,'latent diagnostic' if key.startswith('actual') else 'available at plug-in',x==i))
    for u,v in [('arrival','other'),('arrival','dwell'),('request','dwell'),('urgency','samephase')]:
        for i,ul in enumerate(dims[u][1]):
            for j,vl in enumerate(dims[v][1]):
                masks.append((u+' x '+v,ul+' / '+vl,'available at plug-in',(dims[u][0]==i)&(dims[v][0]==j)))
    masks.extend([('prior_definition','morning_light','previous study cutoff',(hrs<10)&(other<=1)),
                  ('prior_definition','peak_short','previous study cutoff',(hrs>=16)&(hrs<21)&(dwell<4)),
                  ('prior_definition','small_long','previous study cutoff',(rq<12)&(dwell>=8))])
    return np.stack([x.reshape(n,128) for x in data],axis=-1).astype('f4'),[(e,l,scope,m.reshape(n,128)) for e,l,scope,m in masks]

def rstat(sums,counts):
    den=counts.sum();mu=sums.sum()/den;ic=(sums-mu*counts)/den
    return mu,ic
def se(ic):
    return np.sqrt(len(ic)/(len(ic)-1)*np.dot(ic,ic))
def holm(p):
    p=np.asarray(p); out=np.full(len(p),np.nan); ok=np.flatnonzero(np.isfinite(p)); s=ok[np.argsort(p[ok],kind='stable')]
    out[s]=np.minimum(1,np.maximum.accumulate(p[s]*np.arange(len(s),0,-1)));return out
def pathnames(model,names):
    t=model.tree_;d={}
    def visit(k,path):
        if t.children_left[k]==t.children_right[k]:d[k]=' AND '.join(path);return
        f=names[t.feature[k]];v=f'{t.threshold[k]:.7g}';visit(t.children_left[k],path+[f+' <= '+v]);visit(t.children_right[k],path+[f+' > '+v])
    visit(0,[]);return d

def run(project,out,work):
    manifest=json.loads((work/'vehicle_manifest.json').read_text()); names=manifest['models']
    rows=[]; mechanisms=[]; dist=[]; treerows=[]; trees={}; bootrows=[]; truechecks=[]; mixrows=[]
    for r,reg in [(0,'normal'),(1,'stress')]:
        raw=np.load(project/'data'/f'cohort_3_{r}.npz')['day'];n=len(raw); X,masklist=enumerate_slices(raw); del raw
        blocks=sorted(work.glob(f'r{r}_p*.npz'))
        allv=np.concatenate([np.load(f)['v'] for f in blocks],axis=0)
        assert len(allv)==n and np.isfinite(allv).all() and allv.min()>=0.
        U={a:np.ascontiguousarray(allv[:,:,:,i,:].reshape(n,128)) for i,a in enumerate(names)}
        U['H0735']=np.load(project/'cache'/f'3_{r}_legacy_H0735.npy').reshape(n,128)
        del allv
        full=U['FULLintegrated']; boot_inputs=[];boot_specs=[]
        rng=np.random.default_rng(431789)
        tr=np.zeros(n,bool) if r else rng.random(n)<.60
        def put_boot(key,base,case,counts,gs):
            boot_specs.append((key,base,case));boot_inputs.extend([counts,gs])
        for a,b in [(a,'FULLintegrated') for a in REFS]+MECH:
            vals=U[a].astype('d')-U[b];tots=vals.sum(1);is_primary=(a in REFS and b=='FULLintegrated')
            for dim,level,scope,mask in masklist:
                if not is_primary and dim not in ['all','prior_definition','dwell','other','urgency','actual_response_lag','arrival','request']:continue
                pc=mask.sum(1).astype('d');N=int(pc.sum());clust=int((pc>0).sum())
                if not N:continue
                pg=np.sum(vals,axis=1,where=mask);g,ic=rstat(pg,pc);se0=se(ic)
                cn=(128-pc);gd=allse=pval=np.nan
                if cn.sum()>0:
                    ng,ni=rstat(tots-pg,cn);gd=g-ng;allse=se(ic-ni)
                    if min(clust,(cn>0).sum())>=40 and min(N,cn.sum())>=100:
                        pval=2*norm.sf(abs(gd/allse)) if allse>1.e-15 else (1. if abs(gd)<1.e-12 else 0.)
                base=np.sum(U[a],where=mask,dtype='d')/N;target=base-g
                rec=dict(regime=reg,reference=a,candidate=b,dimension=dim,level=level,availability=scope,sessions=N,panels_with_slice=clust,
                         share=N/(128*n),base_unmet=base,candidate_unmet=target,gain_kWh=g,relative_pct=100*g/base if base>0 else np.nan,
                         gain_lo=g-1.96*se0,gain_hi=g+1.96*se0,gain_minus_rest=gd,modifier_lo=gd-1.96*allse,modifier_hi=gd+1.96*allse,p_modifier=pval,
                         contribution_to_total_kWh=pg.sum()/(128*n),signed_net_share=pg.sum()/tots.sum() if abs(tots.sum())>1.e-9 else np.nan)
                if is_primary:
                    z=vals[mask];rec.update(win_gt_point1=(z>.1).mean(),loss_gt_point1=(z<-.1).mean(),
                                             severe_loss_ge1=(z<=-1).mean(),gross_gain_kWh=np.maximum(z,0).mean(),gross_loss_kWh=np.maximum(-z,0).mean())
                    rows.append(rec)
                    if dim in ['all','prior_definition']:
                        put_boot(level,a,'gain',pc,pg)
                        if dim!='all':put_boot(level,a,'rest',cn,tots-pg)
                        ordered=np.sort(z);mass=.1*len(z);whole=int(mass);frac=mass-whole
                        worst=(ordered[:whole].sum()+frac*ordered[whole])/mass;best=(ordered[-whole:].sum()+frac*ordered[-whole-1])/mass
                        m={'regime':reg,'reference':a,'level':level,'sessions':N,'mean_gain':g,'worst10_mean_gain':worst,'best10_mean_gain':best,
                           'mean_absolute_change':abs(z).mean(),'positive_mean_given_positive':z[z>1.e-6].mean() if (z>1.e-6).any() else 0.,
                           'negative_mean_given_loss':z[z< -1.e-6].mean() if (z< -1.e-6).any() else 0.}
                        for q in [.01,.05,.1,.25,.5,.75,.9,.95,.99]:m['p'+str(round(q*100))]=np.quantile(z,q)
                        for th in [.01,.1,.5,1,2]:
                            m[f'win_gt_{th}']=(z>th).mean();m[f'loss_gt_{th}']=(z< -th).mean()
                        if a not in ['old4h','costmix']:
                            xx=U[a][mask]<=.5;yy=full[mask]<=.5
                            for lab,which in [('remain_met',xx&yy),('rescued',~xx&yy),('new_failure',xx&~yy),('remain_unmet',~xx&~yy)]:m[lab]=which.mean()
                        dist.append(m)
                else:mechanisms.append(rec)
            if is_primary and a in ('H0735','costmix','P0M'):
                if r==0:
                    model=DecisionTreeRegressor(max_depth=3,min_samples_leaf=max(4000,int(tr.sum()*128*.045)),random_state=7406)
                    model.fit(X[tr].reshape(-1,len(F)),vals[tr].ravel());trees[a]=model
                model=trees[a];desc=pathnames(model,F);ho=~tr; nx=int(ho.sum()); xx=X[ho].reshape(-1,len(F));y=vals[ho];leaf=model.apply(xx).reshape(nx,128);yp=model.predict(xx).reshape(nx,128)
                ss=(y-yp)**2;r2=1-ss.sum()/((y-y.mean())**2).sum()
                for k,rule in desc.items():
                    mm=leaf==k;cnt=mm.sum(1);ms=np.sum(y,axis=1,where=mm)
                    if not cnt.sum():continue
                    ga,ic=rstat(ms,cnt);cga,cic=rstat(y.sum(1)-ms,128-cnt);ss0=se(ic);ss1=se(ic-cic)
                    treerows.append(dict(regime=reg,eval_set='normal_panel_holdout' if not r else 'all_stress',reference=a,leaf=k,rule=rule,total_eval_panels=nx,panels=(cnt>0).sum(),sessions=int(cnt.sum()),share=cnt.sum()/(128*nx),train_gain=float(model.tree_.value[k].ravel()[0]),test_gain=ga,lo=ga-1.96*ss0,hi=ga+1.96*ss0,modifier=ga-cga,modifier_lo=ga-cga-1.96*ss1,modifier_hi=ga-cga+1.96*ss1,whole_tree_test_R2=r2,loss_gt_point1=(y[mm]<-.1).mean()))
        # Re-use each cluster draw for the slice and complement and for every baseline.
        nums=np.stack(boot_inputs,axis=-1); B=4000;rng=np.random.default_rng(18977+r); nums_res=[]
        for start in range(0,B,50):
            w=rng.multinomial(n,np.ones(n)/n,size=min(50,B-start));m=w@nums;nums_res.append(m[:,1::2]/m[:,::2])
        bs=np.concatenate(nums_res);lookup={s:i for i,s in enumerate(boot_specs)}
        for (lev,a,kind),k in lookup.items():
            if kind!='gain':continue
            q=np.quantile(bs[:,k],[.025,.975]);md=[np.nan,np.nan] if lev=='all' else np.quantile(bs[:,k]-bs[:,lookup[(lev,a,'rest')]],[.025,.975])
            bootrows.append(dict(regime=reg,level=lev,reference=a,replicates=B,lo=q[0],hi=q[1],modifier_lo=md[0],modifier_hi=md[1]))
        # Match official vehicle-harm and panel-level differences with independent reduction.
        old=U['old4h'].astype('d')-full
        off=pd.read_csv(project/'results/historical_release_guards.csv').query('regime==@reg').set_index('metric')
        assert abs((old<-.1).mean()-off.at['harm_vs_seedmean_over_point1','value'])<.00003
        h=U['H0735'].astype('d')-full
        for a in ['P0M','frozen4','costmix','old4h','sLLFgrid','H0735']:
            pg=(U[a].astype('d')-full).mean(1);oo=np.load(project/'results/panel'/f'3_{r}_legacy_{a}.npz')['panels'][:,0]-np.load(project/'results/panel'/f'3_{r}_legacy_FULLintegrated.npz')['panels'][:,0]
            err=abs(pg-oo).max();assert err<1.e-5
            truechecks.append(dict(regime=reg,reference=a,n=n,max_abs_panel_difference=err,mean_gain=pg.mean(),reconstructed_vs_old_harm=(old<-.1).mean()))
        del U,full
    a=pd.DataFrame(rows);df=pd.DataFrame(mechanisms)
    for g,title in [(a,'vehicle_slices'),(df,'component_slices')]:
        g['p_holm_interaction']=holm(g.p_modifier)
        for (r,base,c),ss in g.groupby(['regime','reference','candidate']):
            grand=ss.loc[ss.dimension=='all','gain_kWh'].iloc[0]
            for k,sg in ss.groupby('dimension'):
                if k in ['all','prior_definition']:continue
                assert abs(sg.contribution_to_total_kWh.sum()-grand)<1.e-9
        g.to_csv(out/(title+'.csv'),index=False)
    for (base,dim),ss in a[~a.dimension.isin(['prior_definition','all'])].groupby(['reference','dimension']):
        x=ss[ss.regime=='normal'].set_index('level');y=ss[ss.regime=='stress'].set_index('level')
        if set(x.index)!=set(y.index):continue
        y=y.loc[x.index];p=x.share;q=y.share;u=x.gain_kWh;v=y.gain_kWh
        mix=(q-p)*(u+v)/2;within=(q+p)*(v-u)/2;delta=(q*v-p*u).sum()
        assert abs(mix.sum()+within.sum()-delta)<1.e-9
        mixrows.append(dict(reference=base,partition=dim,delta_stress_minus_normal=delta,composition=mix.sum(),within_slice=within.sum(),n_levels=len(ss)//2))
    for name,rs in [('vehicle_distribution',dist),('subgroup_tree',treerows),('key_cluster_bootstrap',bootrows),('mix_decomposition',mixrows),('vehicle_reconciliation',truechecks)]:
        pd.DataFrame(rs).to_csv(out/(name+'.csv'),index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--work',type=Path,required=True);o=p.parse_args();run(o.project,o.out,o.work)
