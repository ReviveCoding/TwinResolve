"""Paired, cluster-level bootstrap for all named operating contrasts. Unavailable tests retain a multiplicity slot."""
from pathlib import Path
import json,numpy as np,pandas as pd
from scipy.stats import norm
R=Path(__file__).resolve().parents[1];O=R/'results';P=O/'panel';REG=json.load(open(R/'data/registry.json'))
def panels(id):
    fam,env,arm=id.split('.');reg=int(env=='stress');pre=f'3_{reg}_legacy_'
    if fam=='B':
        if arm=='select38':
            parts=[P/(pre+f'select38_{j}.npz') for j in range(3)];return np.mean([np.load(f)['panels'] for f in parts],axis=0) if all(p.exists() for p in parts) else None
        if arm in ('ASAQC','ASAPM','sustainMPC'):return None
    elif fam=='A':arm='A_'+arm
    else:return None
    p=P/(pre+arm+'.npz');return np.load(p)['panels'] if p.exists() else None
def evaluate(refined=False):
    out=[]
    for e,reg in [('normal',0),('stress',1)]:
        rr=[];v=[];costs=[]
        for c in REG['named_contrasts']:
            if c['condition']!=e:continue
            if 'linear_weights' in c:
                cols=[panels(a) for a in c['linear_weights']];weights=list(c['linear_weights'].values())
                if any(a is None for a in cols):continue
                d=sum(l*x[:,0] for l,x in zip(weights,cols));dc=np.zeros(len(d))
            else:
                a,b=panels(c['reference']),panels(c['candidate'])
                if refined and c['candidate'].endswith('.FULL'):
                    p=P/f'3_{reg}_legacy_FULLintegrated.npz'
                    if not p.exists():continue
                    b=np.load(p)['panels']
                if a is None or b is None:continue
                d=a[:,0]-b[:,0];dc=b[:,1]-a[:,1]
            v.append(d);costs.append(dc);rr.append(c)
        if not rr:continue
        X=np.column_stack(v).astype('f8');C=np.column_stack(costs).astype('f8');n=len(X);mu=X.mean(0);cm=C.mean(0)
        xc=X-mu;ss=np.std(X,axis=0,ddof=1);den=ss/np.sqrt(n)
        t_obs=np.divide(mu,den,out=np.zeros_like(mu),where=den>0)
        st=xc/np.where(ss>0,ss,1.);stats=np.c_[st,st**2];steps=50000;ordinary=10000;rng=np.random.default_rng([626241,reg]);boot=[];bc=[];null=[]
        for i in range(0,steps,100):
            w=rng.multinomial(n,np.full(n,1/n),size=min(100,steps-i)).astype(float)/n
            m,var=np.split(w@stats,2,axis=1);se=np.sqrt(np.maximum(var-m*m,1e-18)/(n-1));null.append(m/se)
            if i<ordinary:boot.append(mu+(w@xc));bc.append(w@C)
        sims=np.concatenate(boot);bc=np.concatenate(bc);t=np.concatenate(null)
        for i,c in enumerate(rr):
            two=c['inference_family']=='factor_10' and 'linear_weights' in c
            hits=(abs(t[:,i])>=abs(t_obs[i])) if two else (t[:,i]>=t_obs[i])
            p=(1+hits.sum())/(1+steps) if den[i]>0 else 1.
            lo,hi=np.quantile(sims[:,i],[.025,.975]);slo,shi=np.quantile(sims[:,i],[.05/(2*34),1-.05/(2*34)])
            cl,ch=np.quantile(bc[:,i],[.025,.975]);sim_ch=np.quantile(bc[:,i],1-.025/12)
            out.append(dict(contrast=c['id'],family=c['inference_family'],regime=e,panels=n,gain=mu[i],lo=lo,hi=hi,simul_lo=slo,simul_hi=shi,p_raw=p,delta_cost=cm[i],cost_lo=cl,cost_hi=ch,simul_cost_hi=sim_ch,all_online_models='moment-reduced MPC; published ASA-QC reserved for independent raw-source cohort',zero_variance=bool(den[i]==0)))
    df=pd.DataFrame(out)
    formal=[c['id'] for c in REG['named_contrasts'] if c['inference_family']!='descriptive']
    pv={v:1. for v in formal};pv.update({q.contrast:q.p_raw for q in df.itertuples() if q.contrast in pv})
    order=sorted(pv,key=pv.get);running=0.;adj={}
    for j,c in enumerate(order):running=max(running,min(1.,(len(order)-j)*pv[c]));adj[c]=running
    df['holm34']=df.contrast.map(adj)
    missing=[dict(contrast=c['id'],family=c['inference_family'],regime=c['condition'],all_online_models='no compatible common full cohort yet') for c in REG['named_contrasts'] if c['id'] not in set(df.contrast)]
    if missing:df=pd.concat([df,pd.DataFrame(missing)],ignore_index=True)
    df.to_csv(O/('contrasts_integrated.csv' if refined else 'contrasts.csv'),index=False)
    print('contrasts',len(df),len(out),len(formal),flush=True)
if __name__=='__main__':
 import sys
 evaluate('--graph' in sys.argv)
