"""Acquire the fixed public versions and check Git blob hashes."""
import argparse,json
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request,urlopen
from sites import IN,gitblob
RAW='https://raw.githubusercontent.com/M-Chandana/EV-Charging-Demand-Analytics/2752a681b8a8ec6f7721417ca4c7d6162e025a6b/acn_raw_sessions.csv'
def get(url,path,digest):
    if not path.exists():
        with urlopen(Request(url,headers={'User-Agent':'TwinResolve reproducibility research'}),timeout=90) as response:data=response.read()
        assert gitblob(data)==digest;path.write_bytes(data)
    assert gitblob(path.read_bytes())==digest
def main(path):
    sess=path/'sessions';sess.mkdir(parents=True,exist_ok=True)
    for r in json.loads((IN/'session_public_manifest.json').read_text()):
        get('https://raw.githubusercontent.com/'+r['repo']+'/'+r['commit']+'/'+quote(r['path']),sess/(r['site']+'_'+r['name'].replace(' ','_')),r['sha'])
    get(RAW,path/'acn_raw_sessions.csv','f00ca261f8f2de14d6797db0ce2e23ad2f691fec')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);main(p.parse_args().out)
