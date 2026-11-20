"""Verify released content and independently score saved new and historical study inputs."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
ARCHIVE='TwinResolve_Research_Transfer_Experiments.zip'
def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify():
    files=(ROOT/'SHA256SUMS.txt').read_text().splitlines()
    for line in files:
        digest,name=line.split('  ',1)
        if sha(ROOT/name)!=digest:raise ValueError('Checksum mismatch for '+name)
    return len(files)
def prior(dst):
    src=ROOT/'source_archive'/ARCHIVE
    assert sha(src)=='378b48428b05308b629f1971becbfe040f5cd173b2dac1d71f2379e25a287398'
    with ZipFile(src) as z:z.extractall(dst)
    return dst/'TwinResolve_Research_Transfer'
def setup():
    (ROOT/'cache').mkdir(exist_ok=True)
    old=prior(ROOT/'cache')
    (old/'outputs').mkdir(exist_ok=True)
    return old
def core():
    with tempfile.TemporaryDirectory(prefix='twinresolve-independent-') as tmp:
        t=Path(tmp);w=t/'study';w.mkdir()
        for name in ('inputs','src'):os.symlink(ROOT/name,w/name) if name=='inputs' else shutil.copytree(ROOT/name,w/name)
        for name in ('cache','results','locks'):(w/name).mkdir()
        old=prior(w/'cache')
        env=dict(os.environ,TWIN_PRIOR=str(old),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        subprocess.run([sys.executable,str(w/'src/score.py')],env=env,check=True)
        for out in sorted((w/'results').glob('*.csv')):
            pd.testing.assert_frame_equal(pd.read_csv(out),pd.read_csv(ROOT/'results'/out.name),check_exact=False,rtol=1e-8,atol=1e-8,check_dtype=False)
        for s in ['reserve','tie','continuity','horizon']:
            rs={'reserve':'reserve_grid','tie':'dispatch_grid','continuity':'continuity','horizon':'horizon'}[s]
            d=pd.read_csv(ROOT/'results'/f'{rs}.csv')
            for part in ['confirm','stress']:
                with np.load(ROOT/'inputs'/f'{s}_{part}.npz') as bank:
                    v=bank['scores']
                for r in d[d.split.eq(part)].itertuples():
                    refs={'v2_selective':4 if s=='horizon' else 0,'matched_joint':-2,'uniform':-1,'stage4_locked':6}
                    j=refs[r.reference];a,b=v[:,r.index],v[:,j]
                    ci=lambda x:np.r_[x.mean(),np.quantile(x[np.random.default_rng(849132).integers(len(x),size=(4000,len(x)))].mean(1),[.025,.975])]
                    gg,cc=ci(b[:,0]-a[:,0]),ci(a[:,1]-b[:,1]);np.testing.assert_allclose([*gg,*cc,a[:,0].mean(),b[:,0].mean()],[r.gain,r.lo,r.hi,r.cost_add,r.cost_lo,r.cost_hi,r.unmet,r.baseline_unmet],rtol=1e-8,atol=1e-8)
                    assert bool(r.pass_gate)==bool(gg[0]>=.1 and gg[1]>0 and cc[2]<=.02 and a[:,4].max()==0)
        print('Core: refitted initial policy, rederived all four new confirmation/stress grids and decision gates.')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--core',action='store_true');a.add_argument('--setup',action='store_true');s=a.parse_args()
    if (ROOT/'SHA256SUMS.txt').exists():print('Matched manifest:',verify(),flush=True)
    if s.setup:print('Restored prior code and banks:',setup())
    if s.core:core()
