"""Assemble the distributable reproducibility package using an explicit data allowlist."""
import hashlib
import json
from pathlib import Path
import shutil
from zipfile import ZIP_DEFLATED,ZipFile
from setup_kernel import ROOT

def digest(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def package():
    cache=ROOT/'cache'
    release_files={}
    def reg(src,name=None):
        if not src.is_file():raise FileNotFoundError(src)
        name=name or src.relative_to(ROOT).as_posix();assert name not in release_files
        release_files[name]=src
    for folder in ['src','locks','inputs','results']:
        for p in sorted((ROOT/folder).rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:reg(p)
    for p in sorted((ROOT/'source_archive').glob('*.zip')):reg(p)
    for name in ['README_KO.md','requirements.txt','reproduce.py']:reg(ROOT/name)
    for name in ['TwinResolve_Final_Experiment_Design_KO.md','TwinResolve_Executed_Results_KO.md']:reg(ROOT/'deliver'/name,'documents/'+name)
    for f in ['reproduce.log','new_core_verification.log','v1_rerun_full.log','full_sft.log']:reg(ROOT/'logs'/f)
    for name in ['prompt_index.csv','qwen_forward.csv','qwen_hidden.bin']:reg(cache/name)
    for name in ['fixtures.csv','bench.csv','qwen_forward.csv','qwen_hidden.bin','head_logits_151936.f32','count']:reg(cache/'tool_tasks'/name)
    for p in sorted((cache/'tool_tasks').glob('full_sft_*.npz')):reg(p)
    for name in ['fixtures.csv','scores.csv']:reg(cache/'vl_tasks'/name)
    for name in ['fixtures.csv','timing.csv']:reg(cache/'open_tools'/name)
    for p in sorted((cache/'open_tools').glob('*.out')):reg(p)
    for name in ['fixtures.csv','qwen_forward.csv','qwen_hidden.bin']:reg(cache/'tool_revision'/name)
    # Preserving response distributions uses synthetic contexts and aggregate numerical model records.
    # The acquisition bank is synthetic data, regenerated independently from historical participant files.
    for p in sorted((cache/'acquisition').glob('*.npz')):reg(p)
    manifest=''.join(f'{digest(v)}  {k}\n' for k,v in sorted(release_files.items()))
    dest=ROOT/'deliver/TwinResolve_Experiments_and_Data.zip'
    with ZipFile(dest,'w',compression=ZIP_DEFLATED,compresslevel=5) as archive:
        for k,v in sorted(release_files.items()):archive.write(v,'TwinResolve/'+k)
        archive.writestr('TwinResolve/SHA256SUMS.txt',manifest)
    with ZipFile(dest) as z:
        assert z.testzip() is None
        for k,p in release_files.items():
            assert hashlib.sha256(z.read('TwinResolve/'+k)).hexdigest()==digest(p)
    details={'entries':len(release_files)+1,'sha256':digest(dest),'bytes':dest.stat().st_size}
    (ROOT/'logs/zip_audit.json').write_text(json.dumps(details));print(details)
if __name__=='__main__':package()
