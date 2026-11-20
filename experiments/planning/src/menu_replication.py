"""Secondary locked-configuration menu comparisons on the second wave. No fitting or retuning."""
import numpy as np
import pandas as pd
import joblib
from policies import WORK,OUT,flatstate,queries,old_query,old_actions,outcome,applied,re_scores,ids_for
from evaluate4 import weights,ci
def main():
    m=joblib.load(WORK/'models.joblib');rows=[]
    for split in ('test','stress'):
        xx=[];yy=[]
        for fn in sorted((WORK/'replication'/split).glob('*.npz')):
            with np.load(fn) as d:xx.append(d['x']);yy.append(d['y'])
        x,y=np.array(xx),np.array(yy);s=flatstate(x);score=m['model'].predict(s);risk=m['risk'].predict(s);n=len(x);base_q=old_query(x)
        for label,k,pen,q in [('efficient',5,0,queries(m,x)['valueHP']),('protect',1,.05,base_q),('old38',0,0,base_q)]:
            vals=[]
            for size in (38,26):
                if k==0:actions=old_actions(m['old'],x,q,size)
                else:
                    ids,mask=ids_for(score,size,k);u=re_scores(m['pairs']['weighted'],s,score,ids,mask)
                    if pen:u-=pen*np.take_along_axis(risk,ids,axis=1)
                    a=ids[np.arange(len(s)),u.argmax(1)].reshape(n,8,3);actions=[applied(a,q)]
                vals.append(np.mean([outcome(y,q,a).mean(1) for a in actions],axis=0))
            lost=vals[1][:,0]-vals[0][:,0];upper=np.quantile(weights(n)@lost,.95)
            rows.append((split,label,n,*ci(lost),upper,upper<.002,*ci(vals[1][:,1]-vals[0][:,1])))
    pd.DataFrame(rows,columns='split policy panels lost lo hi upper95 pass_margin extra_cost cost_lo cost_hi'.split()).to_csv(OUT/'replication_menus.csv',index=False)
if __name__=='__main__':main()
