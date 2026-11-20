"""Refit the three confirmatory experiments and the component supplement offline and compare independently in a temporary directory."""
from pathlib import Path
import os,sys,subprocess,tempfile,zipfile,shutil
import pandas as pd
root=Path(__file__).resolve().parent
env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
def run(script,*params):
    subprocess.run([sys.executable,str(root/'src'/script),*map(str,params)],env=env,check=True)
def match(path,f):
    a=pd.read_csv(root/'results'/f);b=pd.read_csv(path/f)
    pd.testing.assert_frame_equal(a,b,rtol=5e-8,atol=2e-8)
run('verify_results.py')
with tempfile.TemporaryDirectory(prefix='twinresolve-repro-') as tmp:
    d=Path(tmp);work=d/'work';work.mkdir();out=d/'results';out.mkdir()
    with zipfile.ZipFile(root/'upstream/TwinResolve_Research_Transfer_Experiments.zip') as z:z.extractall(d)
    source=next(q.parent for q in d.rglob('protocol.json') if (q.parent/'src/bank.py').is_file())
    for f in (root/'inputs/expanded').glob('*.npz'):
        try:os.link(f,work/f.name)
        except OSError:shutil.copyfile(f,work/f.name)
    run('factorial.py',source,root/'fresh_banks',root/'inputs/vehicles',out)
    run('decision_checks.py',source,root/'fresh_banks',root/'inputs/vehicles',out)
    run('expanded_repair.py',source,d/'unused_calibration',work,out)
    run('constant_control.py',source,d/'unused_calibration',work,out)
    run('component_menu.py',source,d/'unused_calibration',work,out)
    run('cost_ceiling.py',work,out)
    run('tail_policy.py',source,root/'fresh_banks',root/'inputs/vehicles',root/'inputs/vehicle_tail',out)
    files=['arm_means.csv','contrasts.csv','factor_effects.csv','vehicle_harm.csv','budgets.csv','oracle.csv','oracle_strength.csv','timely_information.csv','terminal_micro.csv','expanded_effects.csv','constant_control_effects.csv','cost_constrained_ceiling.csv','tail_policy.csv','component_attribution.csv','component_menus.csv','component_panels.csv.gz']
    for f in files:match(out,f)
    print('Refit in a new directory and matched',len(files),'result tables.')
