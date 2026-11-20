from pathlib import Path
import os, sys, json, hashlib, importlib.util
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
PREV=Path(os.environ.get("TR_PREVIOUS",ROOT.parent/"twin_solutions")).resolve()
sys.path.insert(0,str(PREV))
CFG=json.loads((ROOT/"protocol.json").read_text())
DATA=ROOT/"data"
OUT=ROOT/"results"
W=ROOT/"weights"
N=8
QUANTUM=208*8/12000
def save_json(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()
def neural_runtime():
    if not importlib.util.find_spec("torch"):
        for p in [os.environ.get("TR_TORCH"),"/tmp/twinresolve_cpu_20261120"]:
            if p and Path(p).is_dir():sys.path.insert(0,p);break
    import torch
    torch.set_num_threads(1)
    return torch
