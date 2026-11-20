from pathlib import Path
import argparse,json,zipfile,hashlib
import numpy as np,pandas as pd
from sklearn.tree import DecisionTreeRegressor
from vehicle_diagnostics import enumerate_slices, rstat, se, F, REFS

def main(root,out,work,prior):
    names=json.loads((work/'vehicle_manifest.json').read_text())['models']; rows=[];check=[];attrib=[];week_tests=[]
    for r,reg in enumerate(['normal','stress']):
        dd=np.load(root/'data'/f'cohort_3_{r}.npz')['day'];n=len(dd);X,_=enumerate_slices(dd);del dd
        V=np.concatenate([np.load(f)['v'] for f in sorted(work.glob(f'r{r}_p*.npz'))])
        U={a:V[:,:,:,j,:].reshape(n,128) for j,a in enumerate(names)}
        U['H0735']=np.load(root/'cache'/f'3_{r}_legacy_H0735.npy').reshape(n,128);U['RR']=np.load(work/f'rr_{r}.npy')
        d=U['costmix'].astype('d')-U['FULLintegrated']
        if not r:
            tr=np.random.default_rng(431789).random(n)<.60; model=DecisionTreeRegressor(max_depth=3,min_samples_leaf=max(4000,int(tr.sum()*128*.045)),random_state=7406).fit(X[tr].reshape(-1,len(F)),d[tr].ravel())
        else:tr=np.zeros(n,bool)
        h=~tr;t=model.tree_;leaves=np.flatnonzero(t.children_left==t.children_right)
        extreme={'training_best':leaves[t.value[leaves,0,0].argmax()],'training_worst':leaves[t.value[leaves,0,0].argmin()]}
        assigned=model.apply(X[h].reshape(-1,len(F))).reshape(h.sum(),128)
        for key,k in extreme.items():
            m=(assigned==k);cnt=m.sum(1)
            for ref in REFS+['RR']:
                diff=U[ref][h].astype('d')-U['FULLintegrated'][h];sums=np.sum(diff,axis=1,where=m)
                mu,ic=rstat(sums,cnt);stderr=se(ic);cells=diff[m]
                rows.append(dict(regime=reg,selection=key,leaf=k,reference=ref,panels=int((cnt>0).sum()),sessions=int(cnt.sum()),share=m.mean(),gain=mu,lo=mu-1.96*stderr,hi=mu+1.96*stderr,loss_gt_point1=(cells<-.1).mean()))
    pd.DataFrame(rows).to_csv(out/'tree_leaf_cross_baselines.csv',index=False)
    obs=np.load(root/'data/field_fresh.npz');z=np.load(root/'data/field_predictions.npz');ys=obs['y'];n=len(ys);pr={k:v[:n] for k,v in zip(z['names'],z['pred'])}
    d=abs(pr['physical']-ys).mean(1)-abs(pr['treeRes']-ys).mean(1);rising=obs['static'][:,2]>0
    rng=np.random.default_rng(63812)
    for site,sel in [('Caltech',obs['role']=='test'),('Office1',obs['site']=='office_01'),('JPL',obs['site']=='jpl')]:
        traces,first,ix=np.unique(obs['trace'][sel],return_index=True,return_inverse=True);nw,wi=np.unique(obs['week'][sel][first],return_inverse=True)
        den=np.bincount(ix);w=rng.multinomial(len(nw),np.ones(len(nw))/len(nw),size=5000);bsden=w@np.bincount(wi)
        pieces={}
        for label,sg in [('rising',rising[sel]),('falling',~rising[sel])]:
            per_session=np.bincount(ix,weights=d[sel]*sg)/den
            c=w@np.bincount(wi,weights=per_session)/bsden
            pieces[label]=per_session
            attrib.append(dict(site=site,direction=label,events=int(sg.sum()),all_session_denominator=len(traces),contribution_to_total_gain_A=per_session.mean(),ci_lo=np.quantile(c,.025),ci_hi=np.quantile(c,.975)))
        v=pieces['falling']+pieces['rising']
        assert np.allclose(v,np.bincount(ix,weights=d[sel])/den)
        e=abs(pr['physical'][sel]-ys[sel]).mean(1);phys=(np.bincount(ix,weights=e)/den).mean()
        for name,a in [('physical',np.zeros_like(v)),('treeRes',v),('physical_rise_treeRes_fall',pieces['falling'])]:
            improve=a-v; res=w@np.bincount(wi,weights=improve)/bsden
            week_tests.append(dict(site=site,policy=name,session_MAE_A=phys-a.mean(),gain_vs_physical_A=a.mean(),gain_vs_treeRes_A=improve.mean(),lo_vs_treeRes=np.quantile(res,.025),hi_vs_treeRes=np.quantile(res,.975),weeks=len(nw),sessions=len(traces)))
    pd.DataFrame(attrib).to_csv(out/'field_direction_contribution.csv',index=False);pd.DataFrame(week_tests).to_csv(out/'field_direction_switch.csv',index=False)
    with zipfile.ZipFile(prior/'TwinResolve_Vehicle_Slices.zip') as z:
        x=pd.read_csv(z.open('twin_slicing/synthetic_slices.csv'))
        pub=pd.read_csv(z.open('twin_slicing/public_slices.csv'))
        fields=['cohort','slice','comparison','sessions','baseline_unmet','candidate_unmet','mean_gain_kWh','relative_gain_pct','ci_low','ci_high','harmed_over_0.1']
        mask=lambda x: x['slice'].isin(['all','before10 & 0to1','16to21 & lt4','lt12 & ge8'])
        pd.concat([x[mask(x)],pub[mask(pub)]])[fields].to_csv(out/'earlier_5min_policy_crosscheck.csv',index=False)
    slices=pd.read_csv(out/'vehicle_slices.csv')
    disjoint=slices[~slices.dimension.isin(['all','prior_definition'])].copy()
    disjoint['affected_count']=(disjoint.sessions*disjoint.loss_gt_point1).round().astype(int)
    keys=['regime','reference','dimension']
    disjoint['share_of_all_harmed']=disjoint.affected_count/disjoint.groupby(keys).affected_count.transform('sum')
    disjoint[['regime','reference','dimension','level','sessions','loss_gt_point1','affected_count','share_of_all_harmed','gross_loss_kWh']].to_csv(out/'loss_contributions.csv',index=False)
    mf={}
    for f in [root/'delivery/TwinResolve_487_Execution_Ledger.csv',root/'delivery/TwinResolve_Experimental_Results_KO.md',root/'results/contrasts_integrated.csv',root/'data/field_fresh.npz',root/'data/field_predictions.npz',root/'data/cohort_3_0.npz',root/'data/cohort_3_1.npz',prior/'TwinResolve_Vehicle_Slices.zip',prior/'TwinResolve_Dispatch_Expansion_Results.zip']:
        mf[f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
    (out/'input_hashes.json').write_text(json.dumps(mf,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--work',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);a=p.parse_args();main(a.project,a.out,a.work,a.prior)
