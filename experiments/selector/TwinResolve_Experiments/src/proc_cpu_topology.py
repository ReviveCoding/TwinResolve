#!/usr/bin/env python3
import json,os
from pathlib import Path
data=[{k.strip():v.strip() for k,v in (row.split(':',1) for row in block.splitlines() if ':' in row)} for block in Path('/proc/cpuinfo').read_text().strip().split('\n\n')]
allowed=os.sched_getaffinity(0)
print(json.dumps({'cpus':[{'cpu':int(d['processor']),'core':int(d['core id']),'node':0} for d in data if int(d['processor']) in allowed]}))
