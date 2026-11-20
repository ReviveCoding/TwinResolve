"""Post-result sensitivity. Use a field-trained residual booster and let a learned lookup policy decline a query."""
import os,ctypes as ct,numpy as np,pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
import native as nt, fleet_batch as f, grouped_fleet as g,decision_queries as q,field_models
R,D,O=nt.R,nt.D,nt.O
def booster_table():
 z=np.load(D/'field_predictions.npz');m=z['pred'];names=list(z['names']);data=field_models.prepare();idx=data['role']=='lookup';p=m[names.index('treeRes')][idx];phys=m[names.index('physical')][idx];feat=data['static'][idx];mat=np.c_[feat[:,3],p,phys[:,2],phys[:,2],phys[:,2]]
 return (np.trapezoid(mat,[0,4,12,24,60,120,300],axis=1)/300).reshape(5,5,5)
def altinit(r):
 g.initialize_orig(r);lookup=nt.load
 def sub(lut,sc,w,m,s):
    x=lut.copy();x[1]=tree;lookup(x,sc,w,m,s)
 nt.load=sub;nt.tables(r);nt.load=lookup
def query_features(r):
 tr=q.getdata(0,r);val=q.getdata(1,r);te=q.getdata(3,r);y=q.labels(0,r,tr);v=q.labels(1,r,val);yd=y[:,:,:1]-y[:,:,1:]
 model=ExtraTreesRegressor(n_estimators=64,max_features=.85,min_samples_leaf=32,n_jobs=1,random_state=18241).fit(tr['features'].reshape(-1,tr['features'].shape[-1]),yd.reshape(-1,3))
 def values(d):return model.predict(d['features'].reshape(-1,d['features'].shape[-1])).reshape(d['mask'].shape)
 vd=values(val);td=values(te)
 def choose(d,est,th):
    q0=q.selected(est,d['mask']&(est>th),4,np.ones(3,bool),r,0);return q0
 # Units are kWh per affected session. The no-query candidate is among the development candidates.
 cuts=[0.,.0025,.005,.01,.02,.04,.08,np.inf];util=[]
 for h in cuts:
    pi=choose(val,vd,h);x=v[np.arange(len(v))[:,None],np.arange(8),pi];util.append((v[:,:,0]-x).mean())
 selected=cuts[int(np.argmax(util))];dic={};out=[]
 for name,th in [('positive4',0.),('devselect4',selected)]:
    ix=choose(te,td,th);dic['Qopt_'+name]=np.ascontiguousarray(te['coef'][np.arange(len(td))[:,None],np.arange(8),ix],'d')
    out.append(dict(regime=r,arm='Qopt_'+name,threshold=th,queries_per_panel=(ix>0).sum(-1).mean(),training_panels=len(y),development_panels=len(v),budget=4,development_scores=str(util)))
 return dic,out
def main():
 global tree
 tree=booster_table();np.save(D/'exploratory_tree_lookup.npy',tree);orig=f.policy_info;g.initialize_orig=g.initialize;w=int(os.environ.get('WORKERS',3));records=[]
 for r in (0,1):
    special,rr=query_features(r);records+=rr
    def info(a):
        if a.startswith('P2Tree'):return orig('P1'+a[-1])
        if a.startswith('Qopt_'):
            z=list(orig('P1T'));z[6]=a;return tuple(z)
        return orig(a)
    f.policy_info=info;g.initialize=altinit;g.run(3,r,'legacy',['P2TreeM','P2TreeT'],w)
    g.initialize=g.initialize_orig;org=f.configure_data
    def cfg(s,r,e):org(s,r,e);f.params.update(special)
    f.configure_data=cfg;g.run(3,r,'legacy',list(special),w);f.configure_data=org
    pd.DataFrame(records).to_csv(O/'exploratory_lookup_choices.csv',index=False)
if __name__=='__main__':main()
