import urllib.request as u,concurrent.futures,pathlib,hashlib,json,time
import sys
dest=pathlib.Path(sys.argv[1]);dest.mkdir(parents=True,exist_ok=True)
def fetch(row):
 repo,rev,name=row
 info=json.load(u.urlopen('https://huggingface.co/api/models/'+repo+'/tree/'+rev+'?recursive=false',timeout=30))
 item=next(i for i in info if i['path']==name)
 size=item['size'];sha=item['lfs']['oid'];p=dest/name
 url='https://huggingface.co/'+repo+'/resolve/'+rev+'/'+name
 for k in range(3):
  try:
   with u.urlopen(u.Request(url+'?download=true',headers={'User-Agent':'TwinResolve-research/1'}),timeout=90) as f,open(p.with_suffix('.part'),'wb') as out:
    while b:=f.read(4<<20):out.write(b)
   tmp=p.with_suffix('.part')
   if tmp.stat().st_size!=size:raise ValueError(str(tmp.stat().st_size)+'/'+str(size))
   with tmp.open('rb') as ff: assert hashlib.file_digest(ff,'sha256').hexdigest()==sha
   tmp.rename(p);print(name,size,sha,flush=True);return
  except Exception as e:print(name,type(e).__name__,str(e)[:120],flush=True);time.sleep(1+k)
 raise RuntimeError('Model file fetch failed: '+name)
items=[('Qwen/Qwen3-4B-GGUF','bc640142c66e1fdd12af0bd68f40445458f3869b','Qwen3-4B-Q4_K_M.gguf'),('Qwen/Qwen3-VL-2B-Instruct-GGUF','52d6c8ffea26cc873ac5ad116f8631268d7eb503','Qwen3VL-2B-Instruct-Q4_K_M.gguf'),('Qwen/Qwen3-VL-2B-Instruct-GGUF','52d6c8ffea26cc873ac5ad116f8631268d7eb503','mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf')]
with concurrent.futures.ThreadPoolExecutor(3) as ex:list(ex.map(fetch,items))
