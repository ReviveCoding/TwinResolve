"""Recalculate all analytical tables from the included frozen observations."""
from pathlib import Path
import os,subprocess,sys
root=Path(__file__).resolve().parent
out=root/'recomputed';out.mkdir(exist_ok=True)
proj=root/'twin_exec487'; work=root/'vehicle_cache'; src=root/'analysis'
env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
for name,extra in [('operating_field',[]),('vehicle_diagnostics',['--work',work]),('budget_mixtures',['--work',work]),('extended_checks',['--work',work,'--prior',root/'prior']),('verify_results',['--work',work])]:
    cmd=[sys.executable,src/(name+'.py'),'--project',proj,'--out',out,*extra]
    subprocess.run(cmd,check=True,env=env)
print('Results:',out)
