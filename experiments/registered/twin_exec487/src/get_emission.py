from pathlib import Path
from urllib.request import urlopen,Request
import tarfile,json,hashlib
R=Path(__file__).resolve().parents[1];ls=[]
u='https://codeload.github.com/chrisyeh96/sustaingym/tar.gz/eac2a4d5ce4ccf44b13c290edac72532c68e30f5'
with urlopen(Request(u,headers={'User-Agent':'TwinResolve-Research/1.0'}),timeout=65) as res,tarfile.open(fileobj=res,mode='r|gz') as tar:
    for f in tar:
        n=f.name.lower()
        if f.isfile() and ('moer' in n or 'carbon' in n):
            ls.append([f.name,f.size]);print(f.name,f.size,flush=True)
            if (n.endswith(('.csv','.csv.gz','.npz','.parquet')) and f.size<25e6 and len(list((R/'data').glob('moer_*')))<3):
                p=R/'data'/('moer_'+Path(f.name).name);p.write_bytes(tar.extractfile(f).read())
        if f.isfile() and '/data/evcharging/acn_data/' in n and '2021-05' in n:
            site='jpl' if '/jpl/' in n else 'caltech';(R/'data'/('history_'+site+'.csv.gz')).write_bytes(tar.extractfile(f).read())
(R/'data/emission_inventory.json').write_text(json.dumps(ls))
