"""Fetch version-pinned public datasets and optional model weights. Validate before replacing local files."""
import argparse
import hashlib
import json
import shutil
import urllib.parse
import urllib.request
from pathlib import Path
from setup_kernel import ROOT,OLD

def fetch(target,url,digest):
    if target.exists():
        with open(target,'rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()==digest:return
    path=target.with_suffix(target.suffix+'.part');target.parent.mkdir(parents=True,exist_ok=True)
    with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'TwinResolve research reproduction'}),timeout=180) as stream,open(path,'wb') as dest:
        shutil.copyfileobj(stream,dest,1<<20)
    with open(path,'rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=digest:raise ValueError('Unexpected content hash for '+str(target))
    path.replace(target)

def main():
    p=argparse.ArgumentParser();p.add_argument('--weights',action='store_true');p.add_argument('--sessions',action='store_true');a=p.parse_args()
    data=json.loads((ROOT/'inputs/external_sources.json').read_text())
    for k,m in {**data['data'],**(data['weights'] if a.weights else {})}.items():
        fetch(ROOT/'cache'/k,m['url'],m['sha256'])
    if a.sessions:
        folder=ROOT/'cache/sessions';folder.mkdir(exist_ok=True)
        for e in json.loads((OLD/'inputs/session_public_manifest.json').read_text()):
            url='https://raw.githubusercontent.com/'+e['repo']+'/'+e['commit']+'/'+urllib.parse.quote(e['path'])
            target=folder/(e['site']+'_'+e['name'].replace(' ','_'))
            if not target.exists():target.write_bytes(urllib.request.urlopen(url,timeout=60).read())
            data=target.read_bytes();assert len(data)==e['size'] and hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==e['sha']
if __name__=='__main__':main()
