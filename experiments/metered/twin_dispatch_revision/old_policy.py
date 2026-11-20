"""Replay the previous five-seed learned controller on exactly the new vehicles."""
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'twin_integrated/recovery'))
import clean_boulder as arch

if __name__=='__main__':
    arch.engine.init()
    models,threshold=arch.locked_models()
    for split in ['confirmation','stress']:
        d=arch.load_npz(HERE/f'{split}_worlds.npz');d['n']=np.full(len(d['dow']),8)
        a,b,base,out=arch.replay(d,np.arange(len(d['n'])),models,threshold)
        np.savez_compressed(HERE/f'old_{split}.npz',base=base,old=out,first=a,second=b)
        print(split,len(a),flush=True)
