"""Make a self-contained evidence archive. Only public experiment inputs and numerical outputs are included."""
from pathlib import Path
import json,pandas as pd,zipfile,hashlib,io,gzip
R=Path(__file__).resolve().parents[1];base=R.parent;out=R/'delivery';sums={}
def main():
 package=out/'TwinResolve_Experiment_Evidence.zip';temp=out/'TwinResolve_Experiment_Evidence.part'
 with zipfile.ZipFile(temp,'w',allowZip64=True,compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
    def add(name,content,packed=False):
        if name in sums:raise ValueError(name)
        s=content if isinstance(content,bytes) else content.encode();z.writestr(name,s,compress_type=zipfile.ZIP_STORED if packed else zipfile.ZIP_DEFLATED,compresslevel=None if packed else 4);sums[name]=hashlib.sha256(s).hexdigest()
    def src(path,name=None):
        name=name or path.relative_to(base).as_posix();add(name,path.read_bytes(),path.suffix in ('.npz','.gz','.zip'))
    src(R/'README_reproduction_KO.md','README_KO.md')
    src(out/'TwinResolve_Experimental_Results_KO.md','TwinResolve_Experimental_Results_KO.md')
    src(out/'TwinResolve_PreAudit_Results_KO.md','audit/TwinResolve_PreAudit_Results_KO.md')
    src(out/'TwinResolve_487_Execution_Ledger.csv','TwinResolve_487_Execution_Ledger.csv')
    for name in ('TwinResolve_Experiment_Registry.json','TwinResolve_Experimental_Protocol_KO.md'):
        src(base/'twin_global_design_nov20'/'deliveries'/name,'registration/'+name)
    for path in sorted((R/'src').iterdir()):
        if path.is_file() and path.suffix in ('.py','.cpp','.cc','.inc','.sh'):src(path)
    for p in sorted((R/'results').iterdir()):
        if p.is_file():src(p)
    # Published comparator day files are represented in aggregate CSVs. Checkpoint fragments are unnecessary.
    for p in sorted((R/'results/panel').glob('*.npz')):src(p)
    for p in sorted((R/'data').iterdir()):
        if p.is_dir():continue
        if p.name in ('source_Caltech.json','source_JPL.json'):
            rows=json.loads(p.read_text())
            for row in rows:
                if isinstance(row.get('userInputs'),list):row['userInputs']=[{k:v for k,v in e.items() if k in ['kWhRequested','minutesAvailable','modifiedAt']} for e in row['userInputs']]
            add(p.relative_to(base).as_posix(),json.dumps(rows,separators=(',',':')))
        elif p.name in ('history_caltech.csv.gz','history_jpl.csv.gz'):
            csv=pd.read_csv(p,usecols=['arrival','departure','delivered_energy (kWh)']).to_csv(index=False).encode();add(p.relative_to(base).as_posix(),gzip.compress(csv,mtime=0),True)
        elif p.name=='NREL.csv':
            csv=pd.read_csv(p,usecols=['start_date_time'],dtype=str,keep_default_na=False).to_csv(index=False);add(p.relative_to(base).as_posix(),csv)
        else:src(p)
    for p in sorted((R/'data'/'raw').glob('*.gz')):src(p)
    for sub in ('src','data','results','replayed'):
        for p in sorted((R/'archive'/sub).iterdir()):
            if p.is_file() and p.suffix not in ('.so','.pyc'):src(p,'twin_exec487/archive/'+sub+'/'+p.name)
    raw=R/'archive'/'raw_acn'
    for p in sorted(raw.glob('trace*.json')):src(p,'twin_exec487/archive/raw_acn/'+p.name)
    for p in sorted((raw/'traces').glob('*.gz')):src(p,'twin_exec487/archive/raw_acn/traces/'+p.name)
    vendor=R/'vendor'
    for name in ['sustain','acnportal','adacharge','acnportal-experiments']:
        for p in sorted((vendor/name).rglob('*')):
            if not p.is_file() or any(x.startswith('.') or x=='__pycache__' for x in p.relative_to(vendor/name).parts):continue
            if (p.suffix in ('.py','.txt','.md','.json','.ipynb') or p.name.startswith('LICENSE')) and (p.stat().st_size<2000000):src(p)
    for p in sorted((vendor/'legacy').glob('*.zip')):src(p)
    for sub in ('src','input','locks'):
        for p in sorted((base/'twinresolve_next'/sub).iterdir()):
            if p.is_file() and p.suffix not in ('.so','.pyc'):src(p)
    src(base/'twinresolve_next'/'work'/'models.joblib')
    for p in sorted((base/'twin_dl_nov20'/'package').rglob('*')):
        if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ('.so','.pyc'):src(p)
    for p in sorted((R/'logs').glob('*.log')):
        if p.name in {'inference_integrated.log','native_independent.log','native_stress.log','graph_fit.log','archive_validate.log','archive_tariff.log','stochastic.log','parity.log','rolling_reference.log','graph_operating.log','decision_queries.log','exploratory.log','integrated.log','repairs.log','fields.log','field_extract.log','integrated_stress.log','integrated_stress_parallel.log'}:src(p)
    z.writestr('SHA256SUMS.txt',''.join(f'{digest}  {name}\n' for name,digest in sorted(sums.items())))
 temp.replace(package)
 with zipfile.ZipFile(package) as z:
    assert z.testzip() is None
    assert len(z.namelist())==len(set(z.namelist()))==len(sums)+1
    for name,h in sums.items():
        assert hashlib.sha256(z.read(name)).hexdigest()==h
 print('archive validated',len(sums),'files',package.stat().st_size,'bytes',hashlib.sha256(package.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':main()
