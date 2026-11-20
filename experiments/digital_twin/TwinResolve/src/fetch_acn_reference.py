"""Retrieve the two upstream modules used by the independent battery replay."""
import hashlib
from pathlib import Path
from urllib.request import Request, urlopen

COMMIT = '14e723b11339e56ca3afd2bf4969f9e4bc8c2623'
FILES = {'acnsim/base.py':'4ff665dadda39081c5fb496fc1d7ca3784c99b84',
         'acnsim/models/battery.py':'c4090aaff0176379d967fc0c1b36019ee2770d26'}

def main():
    cache = Path(__file__).resolve().parents[1]/'cache/acnref'
    for name, checksum in FILES.items():
        path=cache/name
        if path.exists():
            data=path.read_bytes()
        else:
            url=f'https://raw.githubusercontent.com/zach401/acnportal/{COMMIT}/acnportal/{name}'
            with urlopen(Request(url,headers={'User-Agent':'TwinResolve-reproduction'}),timeout=30) as f:
                data=f.read()
        blob=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
        if blob!=checksum:raise ValueError(name+' differs from pinned upstream source')
        if not path.exists():
            path.parent.mkdir(exist_ok=True,parents=True);path.write_bytes(data)
        print(name,blob)

if __name__=='__main__':main()
