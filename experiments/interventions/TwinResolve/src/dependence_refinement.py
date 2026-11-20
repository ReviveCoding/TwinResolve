"""After the first EV correlation result, freeze residual covariance shrinkage versus direct classification."""
import os,json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from observations import setup,ratio_ci
from setup_kernel import ROOT
THRESH=[(120,12),(240,16),(360,24)]
def feats(z):
    h=z['hour'].to_numpy();return np.column_stack([np.sin(h*np.pi/12),np.cos(h*np.pi/12),z['weekend']])
def donor(tr,ev,T,D):
    indep=np.empty(len(ev));joint=indep.copy()
    for c in ev.cell.unique():
        t=tr[tr.cell==c];t=t if len(t)>=35 else tr
        e=(t['T']<T).to_numpy();s=(t['D']>=D).to_numpy();k=(ev.cell==c).to_numpy()
        indep[k]=e.mean()*s.mean();joint[k]=np.mean(e&s)
    return indep,joint
def run():
    a,n=setup();a['weekend']=(a.dow>=5).astype(int);n['hour']=n.start_date_time.dt.hour+n.start_date_time.dt.minute/60;n['weekend']=(n.start_date_time.dt.weekday>=5).astype(int)
    unseen=[]
    for p in sorted(Path(os.environ['ACN_SESSIONS']).glob('jpl_*.csv.gz')):
        if '2019-09-01' not in p.name and '2020-02-01' not in p.name:continue
        d=pd.read_csv(p);ar=pd.to_datetime(d.arrival,utc=True,format='mixed');de=pd.to_datetime(d.departure,utc=True,format='mixed')
        d['T']=(de-ar).dt.total_seconds()/60;d['D']=d['requested_energy (kWh)'];local=ar.dt.tz_convert('America/Los_Angeles');d['hour']=local.dt.hour+local.dt.minute/60;d['weekend']=(local.dt.weekday>=5).astype(int)
        d['cell']=(d.hour//3).astype(int)*2+d.weekend;d['week']=local.dt.tz_localize(None).dt.to_period('W').astype(str)
        end=pd.Timestamp(p.name.split('_')[2].split('.')[0],tz='America/Los_Angeles')+pd.Timedelta(days=1)
        unseen.append((p.name,d[d.claimed&(d['D']>0)&(d['T']>0)&(de<end)].copy()))
    trials=[('ACN_to_'+name,a[a.cut=='tr'],a[a.cut=='dev'],v) for name,v in unseen]+[('NREL_2021_revisit',n[n.cut=='train'],n[n.cut=='cal'],n[n.cut=='test'])]
    rows=[];paired=[]
    for name,tr,cal,ev in trials:
        for T,D in THRESH:
            yi=lambda z:((z['T']<T)&(z['D']>=D)).astype(int).to_numpy()
            b,j=donor(tr,cal,T,D);x,z=donor(tr,ev,T,D);truth=yi(ev);w=min([0,.25,.5,.75,1],key=lambda t:np.mean(((1-t)*b+t*j-yi(cal))**2))
            models={'independent':x,'paired':z,'shrunken':x+w*(z-x)}
            for k,m in [('logistic',LogisticRegression(C=1,max_iter=300)),('gbdt',HistGradientBoostingClassifier(max_leaf_nodes=7,min_samples_leaf=40,max_iter=50,l2_regularization=3,random_state=17))]:
                m.fit(feats(tr),yi(tr));models[k]=m.predict_proba(feats(ev))[:,1]
            for k,v in models.items():
                loss=(v-truth)**2;rows.append([name,T,D,k,w,len(ev),np.mean(loss)])
                for ref in ['independent','gbdt']:paired.append([name,T,D,k,ref,*ratio_ci((models[ref]-truth)**2-loss,ev.week)])
    pd.DataFrame(rows,columns='cohort deadline demand method calibrated_weight n brier'.split()).to_csv(ROOT/'results/dependence_revision.csv',index=False)
    pd.DataFrame(paired,columns='cohort deadline demand method baseline brier_gain lo hi'.split()).to_csv(ROOT/'results/dependence_revision_paired.csv',index=False)
if __name__=='__main__':run()
