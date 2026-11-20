"""Convert forecast event probabilities to demand/duration estimates from strictly historical conditional means."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from sites import ROOT,SITES,read_sessions,table
def conditional(d,t,value):
    all_mean=d[value].mean();groupmean=d.groupby(t)[value].mean();arr=np.empty((16,2))
    for cell in range(16):
        c=d[d.cell==cell]
        for bit in (0,1):
            v=c.loc[c[t]==bool(bit),value]
            arr[cell,bit]=(v.sum()+24*groupmean.get(bool(bit),all_mean))/(len(v)+24)
    return arr
def build_sessions_profiles(session_folder):
    d=read_sessions(session_folder);weeks=sorted(d[d.stage.eq('test')].week.unique());sites=json.loads((ROOT/'locks'/'site_forecast_choices.json').read_text());med=json.loads((ROOT/'locks'/'forecast_tables.json').read_text());arr=[]
    for w in weeks:
        profiles=[]
        for site in SITES:
            outputs=[]
            for target,value in [('short4','minutes'),('joint','request')]:
                dd=d if target=='short4' else d[d.report];tr=dd[dd.stage.eq('train')];o=dd[dd.site.eq(site)]
                own=tr[tr.site.eq(site)];base=table(tr[tr.site.eq('caltech')],target);local=table(own,target);sh=table(own,target,table(tr,target),72)
                hist=o[o.departure<pd.Timestamp('2020-06-01',tz='America/Los_Angeles')]
                recent=o[(o.departure<w)&(o.departure>=w-pd.Timedelta(days=28))];now=table(recent,target,sh,24) if len(recent) else sh
                cond=conditional(hist,target,value);methods={'fixed_caltech':base,'local_frozen':local,'pooled_shrink':sh}
                for a in (0,.25,.5,1):methods[f'local_update_{a:g}']=(1-a)*sh+a*now
                def expectation(p):return cond[:,0]*(1-p)+cond[:,1]*p
                outputs.append([expectation(base),expectation(methods[sites[site+'_'+target]])])
            probs=np.array(outputs).transpose(1,2,0)
            profiles.extend([med['caltech_fixed'],med[site],probs[0],probs[1]])
        arr.append(profiles)
    arr=np.asarray(arr);assert np.isfinite(arr).all();np.savez_compressed(ROOT/'input'/'past_site_profiles.npz',table=arr,weeks=[str(w.date()) for w in weeks])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('sessions',type=Path);a=p.parse_args();build_sessions_profiles(a.sessions)
