import json,urllib.request as u,sys,hashlib,concurrent.futures
from pathlib import Path
dest=Path(sys.argv[1]);dest.mkdir(exist_ok=True,parents=True)
repo='Qwen/Qwen3-4B-AWQ'
def get(url):
 with u.urlopen(url,timeout=45) as f:return json.load(f)
sha='74d4bd2bd4bff9cafc9345221320bffb08b406a3';tree=get('https://huggingface.co/api/models/'+repo+'/tree/'+sha)
def pull(item):
 name=item['path'];p=dest/name
 if p.exists() and p.stat().st_size==item['size']:return
 with u.urlopen('https://huggingface.co/'+repo+'/resolve/'+sha+'/'+name+'?download=true',timeout=100) as f,p.with_suffix('.incomplete').open('wb') as out:
    while b:=f.read(4<<20):out.write(b)
 tmp=p.with_suffix('.incomplete');assert tmp.stat().st_size==item['size']
 if 'lfs' in item:
    with tmp.open('rb') as ff:assert hashlib.file_digest(ff,'sha256').hexdigest()==item['lfs']['oid']
 tmp.rename(p)
items=[i for i in tree if i['path'].endswith(('.safetensors','.json','.txt','.jinja')) and i['type']=='file']
with concurrent.futures.ThreadPoolExecutor(3) as ex:list(ex.map(pull,items))
(dest/'origin.json').write_text(json.dumps({'model':repo,'revision':sha,'files':[i['path'] for i in items]}))
