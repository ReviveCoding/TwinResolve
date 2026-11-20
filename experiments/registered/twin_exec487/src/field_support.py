from pathlib import Path
import numpy as np,pandas as pd,json
R=Path(__file__).resolve().parents[1];D=R/'data';O=R/'results'
def run():
 f=np.load(D/'field_fresh.npz');z=np.load(D/'field_predictions.npz');names=list(z['names']);models=z['pred'][:,:len(f['y'])];phys=models[names.index('physical')];cal=f['role']=='cal';train=f['role']=='train';y=f['y'];first=f['current0'];rows=[];rr=[]
 for name,p in zip(names,models):
    radii=np.quantile(abs(p[cal]-y[cal]),min(1,np.ceil(.9*(cal.sum()+1))/cal.sum()),axis=0,method='higher')
    for env,mask in [('futureWeeks',f['role']=='test'),('unseenSite',f['site']=='office_01'),('transferJPL',f['site']=='jpl')]:
        scores=(y[mask]>=p[mask]-radii)&(y[mask]<=p[mask]+radii);q=f['static'][mask,:2];within=(q>=f['static'][train,:2].min(0))&(q<=f['static'][train,:2].max(0))
        bridge=mask&np.isfinite(f['ah5']);pred=np.c_[f['static'][bridge,3],p[bridge],phys[bridge,2],phys[bridge,2],phys[bridge,2]];truth=np.c_[first[bridge],y[bridge],f['tail'][bridge]]
        e=abs(pred-truth).mean(0) if bridge.any() else np.repeat(np.nan,7)
        row=dict(id=f'F.{env}.{name}',events=int(mask.sum()),cal_events=int(cal.sum()),observed_command_rectangle_support=float(within.all(1).mean()),coverage90=float(scores.mean()),width90=float(2*radii.mean()),coverage4=scores[:,0].mean(),coverage12=scores[:,1].mean(),coverage24=scores[:,2].mean(),bridge_n=int(bridge.sum()))
        for sec,err in zip([0,4,12,24,60,120,300],e):row[f'bridge_mae_{sec}s']=err
        rows.append(row)
        if name in ('physical','lstmDualABC','treeRes'):
            live=pd.DataFrame(dict(trace=f['trace'][mask],week=f['week'][mask],e=np.abs(p[mask]-y[mask]).mean(1),q=np.abs(phys[mask]-y[mask]).mean(1))).groupby(['week','trace']).mean().reset_index()
            grp=live.groupby('week').agg(e=('e','sum'),q=('q','sum'),n=('e','size')).sort_index();n=len(grp);v=(grp.q-grp.e).to_numpy();counts=grp.n.to_numpy()
            for block in [2,4]:
                rng=np.random.default_rng([51783,block]);starts=rng.integers(0,n,(10000,(n+block-1)//block));sel=(starts[:,:,None]+np.arange(block))%n;sel=sel.reshape(10000,-1)[:,:n];draw=v[sel].sum(1)/counts[sel].sum(1)
                rr.append([row['id'],block,n,v.sum()/counts.sum(),*np.quantile(draw,[.025,.975])])
 pd.DataFrame(rows).to_csv(O/'field_coverage_bridge.csv',index=False);pd.DataFrame(rr,columns='id block_weeks season_weeks gain_vs_physical_A lo hi'.split()).to_csv(O/'field_block_sensitivity.csv',index=False)
if __name__=='__main__':run()
