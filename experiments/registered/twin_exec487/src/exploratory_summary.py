from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1];O=R/'results'
def main():
 rows=[];q=pd.read_csv(O/'exploratory_lookup_choices.csv')
 for r in (0,1):
    def ar(a):return np.load(O/'panel'/f'3_{r}_legacy_{a}.npz')['panels']
    for a,refs in [('P2TreeM',['P0M','P1M']),('P2TreeT',['P0T','P1T']),('Qopt_positive4',['Qv2_none','Qv2_joint_4']),('Qopt_devselect4',['Qv2_none','Qv2_joint_4'])]:
        z=ar(a);sel=q[(q.regime==r)&(q.arm==a)];n=len(z);rng=np.random.default_rng([79150,r])
        for b in refs:
            v=ar(b);d=v[:,0]-z[:,0];vals=np.concatenate([d[rng.integers(0,n,(80,n))].mean(1) for _ in range(125)]);lo,hi=np.quantile(vals,[.025,.975]);rows.append([('normal','stress')[r],a,b,n,d.mean(),lo,hi,(z[:,1]-v[:,1]).mean(),sel.iloc[0].queries_per_panel if len(sel) else np.nan])
 pd.DataFrame(rows,columns='regime candidate reference panels gain lo hi extra_cost query_per_panel'.split()).to_csv(O/'exploratory_results.csv',index=False)
if __name__=='__main__':main()
