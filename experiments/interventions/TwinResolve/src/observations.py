"""Prospective predictors and dependence tests on actually recorded dwell and user-declared energy."""
import os,sys,json
import numpy as np,pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from setup_kernel import ROOT,OLD
sys.path.insert(0,str(OLD/'src'))
import observed
from people_data import nrel
from score import ci
def ratio_ci(delta,grp):
    t=pd.DataFrame({'d':delta,'g':np.asarray(grp)}).groupby('g').d.agg(['sum','size'])
    ix=np.random.default_rng(892).integers(len(t),size=(4000,len(t)));boot=t['sum'].to_numpy()[ix].sum(1)/t['size'].to_numpy()[ix].sum(1)
    return [np.mean(delta),*np.quantile(boot,[.025,.975])]
def setup():
    a=observed.sessions(os.environ['ACN_SESSIONS']);a=a[a.claimed&(a['requested_energy (kWh)']>0)].copy()
    a['D']=a['requested_energy (kWh)'];a['T']=a.duration;a['cell']=(a.hour//3).astype(int)*2+(a.dow>=5).astype(int)
    n=nrel();n['D']=n.kwh_requested;n['T']=n.dwell;n['week']=n.group;n['cell']=(n.start_date_time.dt.hour//3)*2+(n.start_date_time.dt.weekday>=5).astype(int)
    return a,n
def joint_model(train,test,label,rows,contrast):
    # Same empirical marginal samples, exact averaging of all Cartesian pairs for events and unmet-energy proxy.
    pred={}; thresholds=[(120,12),(240,16),(360,24)]
    for mode in ['global','local']:
        for c in np.unique(test.cell):
            g=train[train.cell==c] if mode=='local' else train
            if len(g)<35:g=train
            t=g['T'].to_numpy();d=g['D'].to_numpy();ok=(test.cell==c).to_numpy()
            for T,D in thresholds:
                a=t<T;b=d>=D
                for f,z in [('paired',np.mean(a&b)),('independent',a.mean()*b.mean())]:
                    pred.setdefault((mode,f,f'event_{T}_{D}'),np.empty(len(test)))[ok]=z
            for rate in [1.66,3.33,6.66]:
                cap=np.sort(rate*t/60);cum=np.r_[0,np.cumsum(cap)];ix=np.searchsorted(cap,d)
                unpaired=np.mean((d*ix-cum[ix])/len(cap))
                for f,z in [('paired',np.maximum(d-rate*t/60,0).mean()),('independent',unpaired)]:
                    pred.setdefault((mode,f,f'proxy_{rate}'),np.empty(len(test)))[ok]=z
    for key,p in pred.items():
        mode,f,k=key
        if k.startswith('event'):
            _,T,D=k.split('_');y=((test['T']<int(T))&(test['D']>=int(D))).astype(float).to_numpy();err=(p-y)**2;unit='Brier'
        else:
            rate=float(k.split('_')[1]);y=np.maximum(test['D']-rate*test['T']/60,0).to_numpy();err=(p-y)**2;unit='MSE_kWh2'
        rows.append([label,mode,f,k,unit,len(y),err.mean(),p.mean(),y.mean()])
        if f=='paired':
            other=pred[mode,'independent',k];contrast.append([label,mode,k,unit,len(y),*ratio_ci((other-y)**2-err,test.week)])
def current():
    observed.ROOT=ROOT/'cache/TwinResolve_Research_Transfer';a=observed.currents(return_windows=True);rows=[];contrasts=[]
    for steps in [1,3,6]:
        lag=a[[f'i{j}' for j in range(6)]].to_numpy();y=a[f'h{steps}'].to_numpy();tr=((a.site=='caltech')&(a.period=='2019-05-01')).to_numpy();cal=((a.site=='caltech')&(a.period=='2019-09-01')).to_numpy()
        prior=np.clip(lag[:,-1]+steps*np.median(np.diff(lag[:,-4:],axis=1),axis=1),0,np.maximum(2,1.1*lag.max(1)))
        x=np.column_stack([lag,a.elapsed]);phys=np.column_stack([x,a.Ah,prior]);pred={'persistence':lag[:,-1],'physical_prior':prior}
        for name,features,off in [('wall_ridge',x,0),('PHT_ridge',phys,0),('PHT_residual',phys,prior)]:
            mdl=make_pipeline(StandardScaler(),Ridge(alpha=12)).fit(features[tr],(y-off)[tr]);pred[name]=np.clip(mdl.predict(features)+off,0,90)
        trans=np.abs(lag[:,-1]-lag[:,-2])>=2; chosen={}
        for state in [False,True]:
            use=cal&(trans==state);chosen[state]=min(pred,key=lambda v:np.abs(y[use]-pred[v][use]).mean()) if use.any() else 'persistence'
        pred['transition_gate']=np.where(trans,pred[chosen[True]],pred[chosen[False]])
        for site in ['caltech','jpl']:
            for sub,sl in [('all',np.ones(len(a),bool)),('transition',trans),('steady',~trans)]:
                en=((a.period=='2020-02-01')&(a.site==site)).to_numpy()&sl
                if not en.any():continue
                for name,z in pred.items():
                    e=np.abs(z[en]-y[en]);rows.append([site,5*steps,sub,name,en.sum(),a.loc[en,'trace'].nunique(),e.mean(),(e>2).mean(),np.quantile(e,.95)])
                    d=np.abs(pred['persistence'][en]-y[en])-e;contrasts.append([site,5*steps,sub,name,*ratio_ci(d,a.loc[en,'trace'])])
    pd.DataFrame(rows,columns='site horizon slice model windows traces MAE_A over2A q95'.split()).to_csv(ROOT/'results/current.csv',index=False)
    pd.DataFrame(contrasts,columns='site horizon slice model gain_vs_persistence lo hi'.split()).to_csv(ROOT/'results/current_paired.csv',index=False)
if __name__=='__main__':
    a,n=setup();rows=[];eff=[]
    ac=a[a.cut=='tr'];nt=n[n.cut=='train'];held=n[n.cut=='test']
    for site in ['caltech','jpl']:joint_model(ac,a[(a.cut=='test')&(a.site==site)],'ACN_revisit_'+site,rows,eff)
    joint_model(ac,held,'ACN_to_NREL_external',rows,eff);joint_model(nt,held,'NREL_chronological',rows,eff)
    pd.DataFrame(rows,columns='evaluation pooling dependence outcome metric n loss mean_prediction observed'.split()).to_csv(ROOT/'results/joint_real.csv',index=False)
    pd.DataFrame(eff,columns='evaluation pooling outcome metric n paired_gain lo hi'.split()).to_csv(ROOT/'results/joint_real_contrasts.csv',index=False)
    current()
