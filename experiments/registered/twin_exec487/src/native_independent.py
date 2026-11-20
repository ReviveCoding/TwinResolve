"""Independent-panel shadow cohort. Sample one prespecified case and day from each panel for costly upstream solvers."""
from pathlib import Path
import os,sys,json,multiprocessing as mp,warnings,ctypes as ct
import numpy as np,pandas as pd
import native_episodes as ne
R,D,O=ne.R,ne.D,ne.O
def task(z):
 r,i,j,k,arm=z
 ne.DATA[r]=cohorts[r][i:i+1]
 a=ne.task((r,j,k,arm));a['panel']=i
 return a
def main():
 global cohorts
 ne.DATA=[None,None];cohorts=[np.load(D/f'cohort_3_{r}.npz')['day'] for r in (0,1)]
 src=pd.read_csv(next(D.glob('moer_*SCE*')));ne.EM=src[[f'f{i}' for i in range(1,13)]].to_numpy()
 folder=O/'native_independent';folder.mkdir(exist_ok=True);tasks=[];selection=[]
 for r,n in enumerate([len(t) for t in cohorts]):
    rg=np.random.default_rng([972321,219,r]);panels=rg.choice(np.arange(1,n),48,replace=False)
    for p in panels:
        j=rg.integers(8);k=rg.integers(2);selection.append([r,int(p),int(j),int(k)])
        for arm in ('ASAQC','sustainMPC','ASAPM'):
            if not (folder/f'{r}_{p}_{arm}.json').exists():tasks.append((r,int(p),int(j),int(k),arm))
 (D/'native_independent_selection.json').write_text(json.dumps(selection))
 with mp.get_context('fork').Pool(int(os.environ.get('WORKERS',4))) as pool:
    for n,z in enumerate(pool.imap_unordered(task,tasks,chunksize=1),1):
        _,env,a=z['id'].split('.');r=int(env=='stress');(folder/f"{r}_{z['panel']}_{a}.json").write_text(json.dumps(z))
        if n%36==0:print(n,flush=True)
 pd.DataFrame([json.loads(p.read_text()) for p in sorted(folder.glob('*.json'))]).to_csv(O/'native_independent.csv',index=False)
if __name__=='__main__':
 warnings.filterwarnings('ignore');main()
