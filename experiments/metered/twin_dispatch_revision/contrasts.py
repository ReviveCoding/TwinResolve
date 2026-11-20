"""Paired contrasts of the new rules with the five-seed previous model on fresh panels."""
import sys,json
import numpy as np
import pandas as pd
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'twin_integrated/recovery'))
from verify_release import panel_scores

def summarize():
    rows=[]
    settings=json.loads((D/'locked.json').read_text())
    met=json.loads((D/'meter/locked.json').read_text())
    for s in ['confirmation','stress']:
        z=np.load(D/f'new_{s}.npz')
        zm=np.load(D/f'meter/new_{s}.npz')
        names=list(z['names']); mn=list(zm['names']);o=z['outcomes'];om=zm['outcomes']
        olds=np.load(D/f'old_{s}.npz');np.testing.assert_allclose(olds['base'],o[:,names.index('mix')],rtol=2e-6,atol=1e-5)
        np.testing.assert_allclose(o[:,:7],om[:,:7],atol=1e-10)
        info={'controls':o[:,:1], 'meta':z['meta']}
        panels={n:panel_scores(info,o[:,i]) for i,n in enumerate(names[:7])}
        panels['previous']=panel_scores(info,olds['old'])
        panels['expanded']=panel_scores(info,o[:,names.index(settings['policy'])])
        panels['tuned_sLLF']=panel_scores(info,o[:,names.index(settings['sllf_energy_at_budget'])])
        panels['meter']=panel_scores(info,om[:,mn.index(met['policy'])])
        panels['meter_budget_only']=panel_scores(info,om[:,mn.index(met['energy_at_budget'])])
        for group in ['simple_diagnostics','meter_diagnostics']:
            path=D/group/f'new_{s}.npz'
            zd=np.load(path);nm=list(zd['names'])
            np.testing.assert_allclose(zd['outcomes'][:,:7],o[:,:7],atol=1e-10)
            for i,arm in enumerate(nm[7:],7): panels[group+'_'+arm]=panel_scores(info,zd['outcomes'][:,i])
        size=len(panels['mix']); boot=np.random.default_rng(326015).multinomial(size,np.full(size,1/size),10000)/size
        np.savez_compressed(D/f'panels_{s}.npz',**panels)
        for arm,p in panels.items():
            for ref,v in panels.items():
                diff=p-v; ci=np.quantile(boot@diff,[.025,.975],axis=0)
                for j,metric in enumerate(['unmet','cost','service','tail','harm_share','violations','gross_help','gross_harm']):
                    rows.append([s,arm,ref,metric,v[:,j].mean(),p[:,j].mean(),diff[:,j].mean(),*ci[:,j]])
    pd.DataFrame(rows,columns=['split','candidate','reference','metric','baseline','result','delta','lo','hi']).to_csv(D/'pairwise.csv',index=False)
if __name__=='__main__': summarize()
