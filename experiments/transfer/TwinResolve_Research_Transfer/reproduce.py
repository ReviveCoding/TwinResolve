"""Re-run synthetic confirmatory scoring, the site planners, and the mechanistic study in a fresh copy."""
import argparse,hashlib,json,os,shutil,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def verify():
    entries=(ROOT/'SHA256SUMS.txt').read_text().splitlines()
    for row in entries:
        checksum,name=row.split('  ',1)
        if sha(ROOT/name)!=checksum:raise ValueError('Checksum mismatch for '+name)
    return len(entries)
def compare(a,b):
    left=pd.read_csv(a);right=pd.read_csv(b)
    pd.testing.assert_frame_equal(left,right,check_exact=False,atol=1e-8,rtol=1e-8)
def main(only):
    count=verify()
    print(f'{count} files matched their checksums.',flush=True)
    if only:return
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    with tempfile.TemporaryDirectory(prefix='twinresolve-transfer-') as name:
        folder=Path(name);shutil.copytree(ROOT/'src',folder/'src');shutil.copytree(ROOT/'banks',folder/'banks')
        dest=folder/'outputs';dest.mkdir();shutil.copy(ROOT/'outputs/controller_lock.json',dest)
        for args in [['control.py','score',str(folder/'banks')],['planning.py'],['patching.py']]:
            subprocess.run([sys.executable,str(folder/'src'/args[0]),*args[1:]],check=True,cwd=folder,env=env)
        files=[p for p in dest.iterdir() if '.csv' in p.name]
        for f in sorted(files):compare(ROOT/'outputs'/f.name,f)
        for f in ['planning_audit.json','patch_audit.json']:
            expected=json.loads((ROOT/'outputs'/f).read_text());actual=json.loads((dest/f).read_text())
            if f=='patch_audit.json':
                np.testing.assert_allclose(actual.pop('original_predictor_MAE_A'),expected.pop('original_predictor_MAE_A'),rtol=1e-7,atol=1e-7)
            if f=='planning_audit.json':
                for k in ['gp_MAE','uncorrected_MAE']:
                    np.testing.assert_allclose(actual['grid'].pop(k),expected['grid'].pop(k),rtol=1e-7,atol=1e-7)
            assert expected==actual,f
        print(f'Independent execution reproduced {len(files)} CSV tables and two audit records.',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify-only',action='store_true');main(p.parse_args().verify_only)
