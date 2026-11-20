"""Regenerate the underlying original arm payoffs used in the prior fixed three-policy cost mix."""
import os,sys,json,multiprocessing as mp
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1];L=Path(os.environ.get('TWIN_SOLUTION','/tmp/twin-exec487/solution/TwinResolve_Solutions')).resolve()
for k,v in {'TWIN_BASE':'inputs/base','TWIN_PRIOR':'inputs/prior','TWIN_CAL':'inputs/simulation_calibration.csv','TWIN_MENU_PROJECT':'inputs/menu'}.items():os.environ[k]=str(L/v)
sys.path.insert(0,str(L));import bankrun as br,revision,kernel as k
def main():
 labels=['v2|n4','v2|n6','v2|h6q6','v2|h4_price','v2|h6_price','menu|h6_price']
 idx=[br.NAMES.index(v) for v in labels];br.ARMS=[br.ARMS[i] for i in idx];br.NAMES=labels
 br.P['namespace']=revision.CFG['namespace'];br.SPLITS.update(revision.CFG['splits']);k.init();m=br.load_models();res={}
 for ev in ['confirmation','stress']:
    n=br.SPLITS[ev][1];z=np.load(L/'data/revision'/f'bank_{ev}.npz')
    with mp.get_context('fork').Pool(2,initializer=k.init) as p:
        hist=sorted(p.imap_unordered(br.history,[(ev,i) for i in range(n)],chunksize=1));x,t,meta=[np.stack([v[j] for v in hist]) for j in (1,2,3)];theta,_=br.routes(ev,x,t,m)
        out=sorted(p.imap_unordered(br.dispatch_case,[(ev,i,theta[i],meta[i]) for i in range(n)],chunksize=1))
    scores=np.stack([v for _,v in out]);ref=z['scores'][:,:,idx]
    res[ev]={'panels':n,'raw_max_abs_difference':float(abs(scores-ref).max()),'cols':labels,'unmet_column_max_abs_difference':float(abs(scores[...,0]-ref[...,0]).max()),'raw_sessions':n*8*br.SPLITS[ev][2]*8}
    (R/'results/archive_tariff.json').write_text(json.dumps(res,indent=2));print(ev,res[ev],flush=True)
if __name__=='__main__':main()
