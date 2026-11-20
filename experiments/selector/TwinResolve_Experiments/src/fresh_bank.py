"""Generate genuine independent support histories and futures with the archived simulator."""
import argparse
from pathlib import Path
import sys
p=argparse.ArgumentParser()
p.add_argument("upstream",type=Path);p.add_argument("sample",type=Path);p.add_argument("dest",type=Path);p.add_argument("--workers",type=int,default=5)
args=p.parse_args()
sys.path.insert(0,str(args.upstream/"src"))
import bank
bank.build()
bank.NS=84220673
args.dest.mkdir(exist_ok=True,parents=True)
for split,n in [("confirmation",128),("stress",32)]:
    bank.run(split,n,str(args.sample),args.workers,args.dest)
