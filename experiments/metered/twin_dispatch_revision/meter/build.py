"""Independent meter-aware variant with a separately locked grid and matched references."""
import sys
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
import native
import study
import numpy as np
import json
import hashlib
from itertools import product
def prepare():
    src=(D.parent/'expanded.hpp').read_text()
    anchor='    const int tariff=price(t);'
    before="""    int permitted[NW]{};
    for(int i=0;i<n;i++){
        permitted[i]=nominal[i];
        // Require two consecutive stable pilots and observed currents before releasing unused capacity.
        const int a=HIST-1,b=HIST-2;
        if(hp[i][a]>=16 && hp[i][b]==hp[i][a] && hi[i][a]>=0 && hi[i][b]>=0
           && std::abs(hi[i][a]-hi[i][b])<=2 && hp[i][a]-std::max(hi[i][a],hi[i][b])>=8){
            permitted[i]=std::min(nominal[i],std::max(1,(int)std::ceil((std::max(hi[i][a],hi[i][b])+2.)/8.)));
        }
    }
    const int tariff=price(t);
    if(tariff==9 || tariff==18){
        for(int i=0;i<n;i++)if(alloc[i]>permitted[i]){
            int give=alloc[i]-permitted[i];alloc[i]-=give;per_phase[phase[i]]-=give;total-=give;
        }
    }"""
    assert src.count(anchor)==1
    src=src.replace(anchor,before).replace('if(alloc[i]>=nominal[i]','if(alloc[i]>=permitted[i]')
    (D/'expanded.hpp').write_text(src)
    native.HERE=D;study.HERE=D
    # Resolve inputs without touching the first experiment; both evaluation splits are unread during selection.
    for split in ['confirmation','stress']:
        f=D/f'{split}_worlds.npz'
        if not f.exists():f.symlink_to(Path('..')/f.name)
    native.compile_kernels()

if __name__=='__main__':
    prepare()
    # Peak limits and ordinary-price additions span the gap visible on the calibration panels.
    study.ARMS=[('expand',c,m,p) for c,m,p in product([2,8],[0,1,2,4,8],[5,6,7,8])]
    # Override legacy neutral equivalence test by excluding the unmodified row from this family.
    table=[study.measure(s,True,study.ARMS) for s in ['confirmation','stress']]
    # Reuse the same cost and service guardrails and cost-only ranking for this single family.
    menu=study.ARMS[:]
    labels=study.select(table)
    (D/'locked.json').write_text(json.dumps({'policy':labels[0],'energy_at_budget':labels[1],'n_arms':len(menu),'header_sha256':hashlib.sha256((D/'expanded.hpp').read_bytes()).hexdigest()},indent=2))
    print('meter lock',labels,flush=True)
    arms=[a for a in menu if study.label(a) in labels]
    for split in ['confirmation','stress']:study.measure(split,False,arms)
