"""Retrieve pinned public sources. No personal identifiers are saved in the distributed results."""
import argparse,concurrent.futures,gzip,hashlib,json
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request,urlopen
import pandas as pd
from common import ROOT

def get(url):
    with urlopen(Request(url,headers={'User-Agent':'TwinResolve-public-reproduction/1'}),timeout=35) as r:return r.read()
def blob(b):return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
def main(out):
    sources=ROOT/'inputs';dest=out/'sessions';dest.mkdir(parents=True,exist_ok=True)
    (sources/'traces').mkdir(exist_ok=True)
    manifests=json.loads((sources/'session_public_manifest.json').read_text())
    for r in manifests:
        name=r['site']+'_'+r['name'].replace(' ','_')
        p=dest/name
        if not p.is_file():p.write_bytes(get('https://raw.githubusercontent.com/'+r['repo']+'/'+r['commit']+'/'+quote(r['path'])))
        assert blob(p.read_bytes())==r['sha']
    rec=[];known=json.loads((sources/'trace_public_hashes.json').read_text())
    for f in sorted(dest.glob('*.csv.gz')):
        d=pd.read_csv(f);site,period=f.name.split('_')[:2]
        d['week']=pd.to_datetime(d.arrival,format='mixed',utc=True).dt.tz_convert('America/Los_Angeles').dt.tz_localize(None).dt.to_period('W').astype(str)
        d['sample']=d.session_id.map(lambda s:hashlib.sha256(('twx30|'+str(s)).encode()).hexdigest())
        for _,z in d.sort_values('sample').groupby('week').head(2).iterrows():
            name=z.session_id.replace('_','-').replace(' ','T').replace(':','-').replace('.','-')+'.csv.gz'
            garage='California_Garage_01' if site=='caltech' else 'Arroyo_Garage_01'
            rec.append(dict(site=site,period=period,week=z.week,digest=z['sample'][:16],path=f'time series data/{site}/{garage}/{name}'))
    (sources/'trace_sampling.json').write_text(json.dumps(rec))
    wanted=[r for r in rec if r['digest'] in known]
    def fetch(r):
        p=sources/'traces'/(r['digest']+'.gz')
        if not p.exists():
            url='https://raw.githubusercontent.com/tongxin-li/ACN-Data-Static/abb7cf15cc7108913e965d4375cc7270d532b65f/'+quote(r['path'])
            p.write_bytes(get(url))
        assert hashlib.sha256(p.read_bytes()).hexdigest()==known[r['digest']]
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:list(pool.map(fetch,wanted))
    assert len(wanted)==len(known)
    print('Matched',len(manifests),'session tables and',len(wanted),'trace checksums.')
if __name__=='__main__':
    pa=argparse.ArgumentParser();pa.add_argument('--out',default='public',type=Path);main(pa.parse_args().out)
