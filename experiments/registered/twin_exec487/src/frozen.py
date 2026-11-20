from pathlib import Path
import numpy as np, sys, hashlib, json, ctypes, multiprocessing as mp, os
import joblib
from scipy.stats import norm
from cohort import HOME as R, LEG, NS, offer_starts
import banks4 as b
from followup import chosen
from policies import flatstate,old_query,applied,old_actions,queries,query_features
F=R/'data';RES=R/'results'
def choose(split,reg):
    path=F/f'pars_{split}_{reg}.npz'
    if path.exists() and len(np.load(path)['fixed'])==len(np.load(F/f'cohort_{split}_{reg}.npz')['x']):return dict(np.load(path))
    m=joblib.load(LEG/'work/models.joblib')
    x=np.load(F/f'cohort_{split}_{reg}.npz')['x']
    result={}
    for i in range(0,len(x),64):
        xx=x[i:i+64];n=len(xx);states=flatstate(xx);sc=m['model'].predict(states);ri=m['risk'].predict(states)
        ef=chosen(m['pairs']['weighted'],states,sc,5);sa=chosen(m['pairs']['weighted'],states,sc,1,.05,ri)
        q0=old_query(xx);q1=queries(m,xx)['valueHP'];mix=(np.array([np.random.default_rng([NS,split,reg,j,998]).random() for j in range(i,i+n)])<.5)[:,None]
        act=np.where(mix,applied(ef,q1),applied(sa,q0));view=np.where(mix,q1,q0)
        theta=b.theta(xx,bool(reg));pan=np.arange(n)[:,None];case=np.arange(8)
        olds=old_actions(m['old'],xx,q0)
        vals={'fixed':theta[pan,case,q0,b.FIX],'mix':theta[pan,case,view,act], 'views':view,'old_q':q0,'actions':act,'allact':np.where(mix[...,None],ef,sa),'qscore':m['query'].predict(query_features(xx)).reshape(n,8,2)}
        for j,v in enumerate(olds):vals['old'+str(j)]=theta[pan,case,q0,v]
        for k,v in vals.items():result.setdefault(k,[]).append(v)
    d={k:np.concatenate(v) for k,v in result.items()};np.savez_compressed(path,**d);return d
def init():
    global func
    func=ctypes.CDLL(str(R/'archive/replayed/plant.so')).replay_sensitivity
    af=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS');ai=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS');t=ctypes.c_int
    func.argtypes=[af,t,af,t,af,t,t,t,ctypes.c_double,ai,t];func.restype=None
def evaluate(task):
    i,j=divmod(task,8); out=[]
    for k in (0,1):
        day=days[i,j,k];r=[]
        for pn,c in [('fixed',0),('mix',4)]:
            v=np.zeros(14);logs=np.zeros(6,'i');func(day,8,pars[pn][i,j],1,v,int(starts[i,j,k]),2 if c else 0,c,.075,logs,0);r.append(v)
        out.append(r)
    return np.stack(out)
def lock():
    global days,pars,starts
    counts=[];sds=[]
    for reg in (0,1):
        pars=choose(1,reg);f=np.load(F/f'cohort_1_{reg}.npz');days=f['day'];starts=offer_starts(1,reg,len(days))
        with mp.get_context('fork').Pool(4,initializer=init) as pool:v=np.stack(pool.map(evaluate,range(len(days)*8),chunksize=16)).reshape(len(days),8,2,2,14)
        gain=v[:,:,:,0,0].mean((1,2))-v[:,:,:,1,0].mean((1,2));sd=gain.std(ddof=1)
        sds.append(sd);counts.append(max(512,int(np.ceil(((norm.ppf(1-.05/(2*34))+norm.ppf(.80))*sd/.01)**2))))
    (F/'size_lock.json').write_text(json.dumps(dict(panels=counts,development_sds=sds,contrast='H0735 versus archived four-offer policy',seed_namespace=NS,development_panels=256),indent=2))
    print('locked',counts,sds,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='lock':lock()
    else:
        for r in (0,1):choose(int(sys.argv[1]),r)
