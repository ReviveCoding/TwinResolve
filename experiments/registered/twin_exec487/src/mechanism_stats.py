from pathlib import Path
import numpy as np,pandas as pd,itertools
R=Path(__file__).resolve().parents[1];O=R/'results';rows=[]
for fam,envs,path in [('P',['hard','smooth','carryover'],'pulse_case_regret.npz'),('V',['hard','smooth','lateMissing'],'query_case_regret.npz')]:
 z=np.load(O/path)
 for eid,e in enumerate(envs):
    ids=[k for k in z if k.startswith(f'{fam}.{e}.')]
    mat=np.column_stack([z[f'{fam}.{e}.'+(k.split('.')[-1].split('_')[0]+'_repeat' if fam=='P' else 'fixedType')]-z[k] for k in ids])
    rg=np.random.default_rng([81955,eid,ord(fam)]);n=len(mat);sims=[]
    for j in range(100):
        mult=rg.multinomial(n,np.full(n,1/n),size=100);sims.append(mult@mat/n)
    a,b=np.quantile(np.concatenate(sims),[.025,.975],axis=0)
    for k,v,l,h in zip(ids,mat.mean(0),a,b):rows.append([k,n,v,l,h])
pd.DataFrame(rows,columns='id n gain_vs_reference_A_slot lo hi'.split()).to_csv(O/'mechanism_contrasts.csv',index=False)
