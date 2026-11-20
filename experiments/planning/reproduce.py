"""Audit the archive, refit and independently reproduce numerical results in a new folder."""
from pathlib import Path
import argparse,hashlib,os,shutil,subprocess,sys
ROOT=Path(__file__).resolve().parent
def check_archive():
    checksum=ROOT/'SHA256SUMS.txt'
    if not checksum.exists():raise SystemExit('SHA256SUMS.txt is required')
    n=0
    for line in checksum.read_text().splitlines():
        digest,rel=line.split('  ',1)
        if hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()!=digest:raise SystemExit('Checksum mismatch: '+rel)
        n+=1
    print('Verified',n,'archived files.')
def main():
    p=argparse.ArgumentParser();p.add_argument('--verify-only',action='store_true');p.add_argument('--output',type=Path);p.add_argument('--regenerate-banks',action='store_true');p.add_argument('--fetch-public',action='store_true');p.add_argument('--sessions',type=Path);p.add_argument('--raw',type=Path);a=p.parse_args()
    check_archive()
    if a.verify_only:return
    if a.output is None:raise SystemExit('Choose a new --output directory')
    if (a.sessions is None)!=(a.raw is None):raise SystemExit('Supply both --sessions and --raw')
    work=a.output.resolve();work.mkdir(parents=True,exist_ok=False)
    for name in ('src','input'):shutil.copytree(ROOT/name,work/name,ignore=shutil.ignore_patterns('__pycache__','*.so','*.pyc'))
    for sub in ('locks','work','results'):(work/sub).mkdir()
    for f in (ROOT/'locks').glob('*.md'):shutil.copy2(f,work/'locks'/f.name)
    env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1','PYTHONPATH':str(work/'src')}
    def run(*a):subprocess.run([sys.executable,*map(str,a)],cwd=work,env=env,check=True)
    def cp(folder):
        folder.mkdir(exist_ok=True,parents=True)
        source=ROOT/folder.relative_to(work)
        for f in source.glob('*.npz'):
            out=folder/f.name
            try:os.link(f,out)
            except OSError:shutil.copy2(f,out)
    run('-c','import banks4 as b;b.build()')
    if not a.regenerate_banks:
        for stage in ('train','dev','cal','test','stress'):cp(work/'work'/stage)
    else:run('src/banks4.py','train','dev','cal')
    run('src/evaluate4.py','choose')
    if a.regenerate_banks:run('src/banks4.py','test','stress')
    run('src/evaluate4.py','test');run('src/diagnose.py')
    if a.fetch_public:
        run('src/fetch_public.py','public_inputs');a.sessions=work/'public_inputs/sessions';a.raw=work/'public_inputs/acn_raw_sessions.csv'
    if a.sessions:
        args=(a.sessions.resolve(),a.raw.resolve());run('src/sites.py',*args);run('src/profiles.py',args[0]);run('src/timed_forecasts.py',*args);run('src/historical_benchmarks.py',*args);run('src/record_replay.py',*args)
    run('src/site_control.py');run('src/followup.py','lock')
    if a.regenerate_banks:run('src/followup.py','run')
    else:
        for stage in ('test','stress'):cp(work/'work/replication'/stage)
        run('src/followup.py','score')
    run('src/menu_replication.py');run('src/validate.py')
    import pandas as pd
    outputs=sorted((work/'results').glob('*.csv'))+sorted((work/'results').glob('*.csv.gz'))
    for f in outputs:
        if f.name=='inference_timing.csv':continue
        previous=pd.read_csv(ROOT/'results'/f.name);current=pd.read_csv(f)
        pd.testing.assert_frame_equal(previous,current,check_dtype=False,rtol=1e-7,atol=2e-8)
    print('Matched',len(outputs)-1,'numerical tables. Timing is machine-specific.')
if __name__=='__main__':main()
