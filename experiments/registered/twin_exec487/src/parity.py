"""Re-run the same independently sampled complete panels across the early and final field-model fits."""
from pathlib import Path
import numpy as np,pandas as pd
import native as nt, fleet_batch as f
from cohort import NS
def main():
 rows=[]
 for r in (0,1):
    f.configure_data(3,r,'legacy');nt.lib();nt.tables(r)
    ix=np.random.default_rng([750982,r]).choice(len(f.days),16,replace=False)
    for arm in ('H0735','frozen4','P0M','P1M','P0T','P1T','FULL'):
        z=np.load(nt.O/'panel'/f'3_{r}_legacy_{arm}.npz')['panels'];u,ne,h,cad,rule,b,typ,th,mu=f.policy_info(arm);pars=f.querypars(typ[6:]) if typ.startswith('query_') else f.params[typ]
        for p in ix:
            vs=np.stack([nt.run(f.days[p,j,k],pars[p,j],f.starts[p,j,k],u,0,ne,h,cad,mu,(p*8+j)*2+k+r*530739,rule,b,th)[0][:6] for j in range(8) for k in (0,1)])
            v=vs.mean(0);rows.append([r,int(p),arm,*abs(v-z[p,:6])])
 df=pd.DataFrame(rows,columns='regime panel arm unmet_diff cost_diff service_diff peak_diff issued_diff solve_diff'.split());df.to_csv(nt.O/'model_version_parity.csv',index=False);print(df.groupby('arm').unmet_diff.max())
if __name__=='__main__':main()
