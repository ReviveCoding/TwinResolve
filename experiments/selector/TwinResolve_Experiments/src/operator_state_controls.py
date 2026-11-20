"""Hold training rows fixed and compare raw string features with normalized observable state."""
import re,sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
out=Path(sys.argv[1]);d=pd.read_csv(out/'operator_tasks.csv.gz');train=d.split.to_numpy()==0
def unpack(s):
    old=re.fullmatch(r'evidence=(\d+) time=(\d+) cutoff=(\d+) queries=(\d+) updated=(\d+) verified=(\d+) unit=(Wh|kWh)',s)
    if old:
        e,t,c,q,u,v=map(int,old.groups()[:6]);unit=old.group(7)
    else:
        m=re.fullmatch(r'cutoff (\d+), update (\d+), verification (\d+), evidence (\d+) at (\d+), remaining queries (\d+), units (Wh|kWh)',s)
        c,u,v,e,t,q=map(int,m.groups()[:6]);unit=m.group(7)
    return [e,t,c,q,u,v,int(unit=='Wh'),c-t]
a=np.array([unpack(s) for s in d.desc]);y=d.gold.to_numpy();text=TfidfVectorizer(analyzer='char',ngram_range=(2,4),min_df=2)
xt=text.fit_transform(d.loc[train,'desc']);xv=text.transform(d.loc[~train,'desc']);rows=[]
for seed in [17,43,97]:
    for label,learner,x0,x1 in [('raw_char_logit',LogisticRegression(max_iter=500,random_state=seed),xt,xv),
                                 ('parsed_values_tree',DecisionTreeClassifier(max_depth=4,min_samples_leaf=2,random_state=seed),a[train,:7],a[~train,:7]),
                                 ('parsed_margin_tree',DecisionTreeClassifier(max_depth=4,min_samples_leaf=2,random_state=seed),a[train],a[~train])]:
        learner.fit(x0,y[train]);pred=learner.predict(x1);pan=(pred==y[~train]).reshape(64,4);rows.append((label,seed,pan.mean(),pan.all(axis=1).mean()))
pd.DataFrame(rows,columns='method seed accuracy four_task_all_correct'.split()).to_csv(out/'operator_state_controls.csv',index=False)
