"""Group-paired policy effects and executable, independent rule controls for the four-action audit."""
from pathlib import Path
import re,sys,json,math
from scipy.stats import binomtest
import numpy as np
import pandas as pd
out=Path(sys.argv[1]);rng=np.random.default_rng(27091)
def ci(x):
    x=np.array(x);p=x[rng.integers(len(x),size=(2000,len(x)))].mean(axis=1);return (float(x.mean()),*np.quantile(p,[.025,.975]))
def parse(desc):
    m=re.fullmatch(r'cutoff (\d+), update (\d+), verification (\d+), evidence (\d+) at (\d+), remaining queries (\d+), units (Wh|kWh)',desc)
    assert m
    cut,updated,verified,evidence,stamp,queries=map(int,m.groups()[:-1])
    if verified:return 3
    if updated:return 2
    if evidence and stamp<=cut:return 1
    return 0 if queries>0 else 3
if (out/'operator_predictions.csv.gz').exists():
    data=pd.read_csv(out/'operator_tasks.csv.gz');d=data[data.split==1]
    pred=pd.read_csv(out/'operator_predictions.csv.gz')
    lookup={};outrows=[]
    for mode,t in pred.groupby('mode'):
        per=np.stack([(s.sort_values('row').prediction.values==d.gold.values).reshape(64,4) for _,s in t.groupby('seed')])
        lookup[mode]=(per.mean((0,2)),per.all(2).mean(0))
    maj=int(data[data.split==0].gold.mode().iloc[0]);views={'rule':[parse(s) for s in d.desc],'most_frequent_train':np.repeat(maj,len(d))}
    for mode,v in views.items():
        m=(np.array(v)==d.gold.values).reshape(64,4);lookup[mode]=(m.mean(1),m.all(1).astype(float))
    assert lookup['rule'][0].min()==1
    for method,base in [('base','most_frequent_train'),('random','base'),('high_error','random'),('curriculum','random'),('curriculum','high_error'),('curriculum','base'),('rule','base')]:
        p,q=lookup[method];b,c=lookup[base];outrows.append((method,base,*ci(p),*ci(p-b),*ci(q),*ci(q-c)))
    pd.DataFrame(outrows,columns='method baseline accuracy accuracy_lo accuracy_hi gain gain_lo gain_hi group_all group_lo group_hi group_gain group_gain_lo group_gain_hi'.split()).to_csv(out/'operator_effects.csv',index=False)
def exact_paired_bootstrap(delta):
    a=np.asarray(delta,int);n=len(a);p=np.asarray([(a==-1).mean(),(a==0).mean(),(a==1).mean()]);weights=np.zeros(2*n+1)
    for minus in range(n+1):
        for plus in range(n-minus+1):
            zero=n-minus-plus
            weights[n+plus-minus]+=math.comb(n,minus)*math.comb(n-minus,plus)*p[0]**minus*p[1]**zero*p[2]**plus
    assert np.isclose(weights.sum(),1);grid=np.arange(-n,n+1)/n
    lo,hi=grid[np.searchsorted(np.cumsum(weights),[.025,.975])];return a.mean(),lo,hi
vis=[];paired=[]
for fmt,path in [('free','vision_pairs.csv'),('typed','vision_typed_pairs.csv')]:
    if not (out/path).exists():continue
    d=pd.read_csv(out/path,dtype={'response':str,'gold':str,'final_state':str},keep_default_na=False)
    for mode,g in d.groupby('path'):
        valid=g.response.isin(list('1234'));ok=g.final_state==g.gold
        vis.append((fmt,mode,len(g),int(ok.sum()),int((~valid).sum()),int((valid & ~ok).sum()),ok.mean(),*binomtest(int(ok.sum()),len(ok)).proportion_ci(method="wilson"),int((g.received>g.cutoff).sum())))
    q=d.assign(ok=(d.final_state==d.gold).astype(float)).pivot(index='pair',columns='path',values='ok')
    plus=int(((q.screen==1)&(q.api_text==0)).sum());minus=int(((q.screen==0)&(q.api_text==1)).sum())
    paired.append((fmt,*exact_paired_bootstrap(q.screen-q.api_text),plus,minus,binomtest(plus,plus+minus,.5).pvalue if plus+minus else 1.0))
if vis:
    pd.DataFrame(vis,columns='format path pairs correct invalid wrong_button accuracy lo hi late'.split()).to_csv(out/'vision_summary.csv',index=False)
    pd.DataFrame(paired,columns='format screen_minus_text lo hi only_screen_correct only_text_correct paired_exact_p'.split()).to_csv(out/'vision_contrasts.csv',index=False)
