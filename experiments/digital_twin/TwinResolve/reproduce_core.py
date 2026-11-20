"""Rebuild the three locked selectors in a new directory and compare every published panel."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import pandas as pd

ROOT=Path(__file__).resolve().parent


def run():
    digest=hashlib.sha256((ROOT/'cache/paired_bank.npz').read_bytes()).hexdigest()
    if digest!='90440c77900317da65a97c646bded66afe7fbfd32e700d436e2c2f6e4988e31e':
        raise ValueError('Synthetic experiment bank differs from the released bank.')
    env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
    with tempfile.TemporaryDirectory(prefix='twinresolve_reproduce_') as tmp:
        target=Path(tmp)
        for name in ('src','cache','results'):
            (target/name).mkdir()
        shutil.copy2(ROOT/'src/experiment.py',target/'src')
        shutil.copy2(ROOT/'cache/paired_bank.npz',target/'cache')
        subprocess.run([sys.executable,'src/experiment.py','score'],cwd=target,env=env,check=True)
        names=['sim_panels.csv.gz','sim_cases.csv.gz','sim_summary.csv']
        counts={}
        for name in names:
            original=pd.read_csv(ROOT/'results'/name)
            repeated=pd.read_csv(target/'results'/name)
            pd.testing.assert_frame_equal(original,repeated,rtol=1e-10,atol=1e-11)
            counts[name]=len(repeated)
        original=json.loads((ROOT/'results/sim_primary.json').read_text())
        result=json.loads((target/'results/sim_primary.json').read_text())
        a=original['ood_1.0']['unmet_delta']
        b=result['ood_1.0']['unmet_delta']
        if max(abs(i-j) for i,j in zip(a,b))>1e-10:raise AssertionError((a,b))
        print(json.dumps({'matched_rows':counts,'primary_delta_and_ci':b,'bank_sha256':digest},indent=2))

if __name__=='__main__':run()
