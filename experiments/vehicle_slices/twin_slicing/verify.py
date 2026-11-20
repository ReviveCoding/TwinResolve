"""Verify every comparison and vehicle count against the included analysis-ready tables."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
from slices import mask
def match(source,results):
    semantics={'vs_mix':('base','candidate'),'vs_matched_sllf':('matched_sllf','candidate'),'vs_standard_sllf':('plain_sllf','candidate'),
               'vs_previous':('previous','candidate'),'previous_vs_mix':('base','previous'),'guarded_vs_mix':('base','guarded')}
    for (sl,comp),group in results.groupby(['slice','comparison']):
        assert len(group)==1
        q=group.iloc[0]; a,b=semantics[comp]; idx=mask(source,() if sl=='all' else sl.split(' & '))
        d=source.loc[idx]; gain=d[a]-d[b]
        assert len(d)==q.sessions and d.panel.nunique()==q.clusters_with_slice
        np.testing.assert_allclose([d[a].mean(),d[b].mean(),gain.mean(),(gain>.1).mean(),(gain<-.1).mean()],
                                   [q.baseline_unmet,q.candidate_unmet,q.mean_gain_kWh,q['helped_over_0.1'],q['harmed_over_0.1']],atol=1e-9)
    return len(results)
if __name__=='__main__':
    sim=pd.read_csv(HERE/'synthetic_slices.csv');pub=pd.read_csv(HERE/'public_slices.csv');count=0
    for s in ['confirmation','stress']:
        source=pd.read_csv(HERE/'inputs'/f'holdout_{s}.csv.gz')
        count+=match(source,sim[sim.cohort==s])
    for s in ['field','boulder_clean']:
        source=pd.read_csv(HERE/'inputs'/f'public_{s}.csv.gz')
        for (site,lag),f in source.groupby(['site','lag']):
            count+=match(f,pub[pub.cohort==f'{site}_{lag}'])
    print(count,'paired result rows verified.')
