from pathlib import Path
import numpy as np,pandas as pd,sys,json,os,time,multiprocessing as mp,hashlib
from threadpoolctl import threadpool_limits
import native as nt
from cohort import NS,offer_starts
from frozen import choose
import banks4 as b
R,D,O=nt.R,nt.D,nt.O
CACHE=nt.WORK;RESULT=O/'panel';RESULT.mkdir(exist_ok=True)
spec={'legacy':0,'live4':1,'live14':2,'wake4':3,'smooth':7,'price':8,'capacity':9,'phase':10,'missing':11,'noise':12,'earlyDemand':13,'lateQuery':16,'priceCapacity':14,'phaseMissing':15}
def policy_info(a):
 h=48;cad=3;mode=neural=rule=budget=0;par='mix';th=.075;mu=1.
 if a.startswith('cost_'):
    _,arm,v=a.split('_');pp=list(policy_info(arm));pp[8]=float(v);return tuple(pp)
 if a=='H0735':par='fixed'
 elif a.startswith('select38_'):par='old'+a[-1]
 elif a=='mix50':pass
 elif a in ('frozen1','frozen4'):rule=2;budget=int(a[-1])
 elif a in ('RR','EDF','LLF','sLLFgrid','QCfast'):mode=['RR','EDF','LLF','sLLFgrid','QCfast'].index(a)+1;cad=1;h=72;par='uncorr'
 elif a in ('P0M','P1M','P0T','P1T','FULL') or a.startswith(('A_','G_','Q_')):
    mode=6;h=72;cad=1;neural=int(a in ('P1M','P1T','FULL') or a.startswith('Q_') or a in ('G_lstmExact',));rule=12 if a.endswith('T') or a.startswith(('Q_','G_')) else 0;budget=4 if rule else 0;th=0.
    if a=='FULL':mode=7;rule=18;budget=4;par='query_joint_4'
    if a.startswith('Q_'):par='query_'+a[2:]
    if a.startswith('G_'):
        g=a[2:];rule={'set':12,'graph':18,'shuffle':19,'noPhase':20,'noFeeder':21,'tcnSet':11,'finiteDiff':17,'statExact':22,'lstmExact':23,'resetDebt':24,'independentRepair':25}[g];budget=4
    if a.startswith('A_'):
        z=a[2:];rp={'none':0,'directRate':11,'directHarm':11,'benefitOnly':14,'independentWorld':15,'pairedPenalty':16,'scalarFiniteDiff':17}
        if z in rp:rule=rp[z];budget=4 if rule else 0
        else:
            axis,sc,n=z.split('_');rule={('wall','direct'):10,('pht','direct'):11,('wall','pairedABC'):13,('pht','pairedABC'):12}[axis,sc];budget=int(n)
 elif a.startswith('prior_'):par='joint' if a.endswith('joint') else 'uniform';h=48
 return (mode,neural,h,cad,rule,budget,par,th,mu)
def configure_data(split,reg,sc):
 global days,starts,params,X,MIX,fix,qs,act,TH,REG,SPLIT,EV,qcache
 REG=reg;SPLIT=split;EV=sc;qcache={}
 z=np.load(D/f'cohort_{split}_{reg}.npz');X=z['x'];days=z['day'];n=len(days);starts=offer_starts(split,reg,n)
 p=choose(split,reg);params=p;MIX=p['mix'];fix=p['fixed'];qs=p['qscore'];act=p['allact'];TH=None
 if sc in ('phase','phaseMissing','earlyDemand'):
    rg=np.random.default_rng([NS,split,reg,708]);ii=np.argsort(rg.random(days.shape[:-1]),axis=-1)[...,:2];idx=np.indices(ii.shape[:-1])
    if sc=='earlyDemand':
        for k in range(2):
            j=idx[0],idx[1],idx[2],ii[...,k];d=days[j];d[...,1]=np.maximum(d[...,0]+1,d[...,1]-6);d[...,3]*=1.2;days[j]=d
    else:
        ph=days[...,10];peak=np.stack([(ph==v).sum(-1) for v in range(3)],-1).argmax(-1)
        for k in range(2):ph[idx[0],idx[1],idx[2],ii[...,k]]=peak
 # Retain one deterministic assignment to the archived 3-seed old38 as well as its individual arms.
 params['uncorr']=np.zeros_like(fix);params['uncorr'][...,4]=reg
 params['uniform']=b.theta(X,bool(reg))[np.arange(n)[:,None],np.arange(8),p['old_q'],b.FIX]
 params['joint']=b.theta(X,bool(reg))[np.arange(n)[:,None],np.arange(8),p['old_q'],b.NAMES.index('HP@0.735') if 'HP@0.735' in b.NAMES else b.FIX]
def querypars(name):
 global TH
 if name in qcache:return qcache[name]
 if TH is None:TH=b.theta(X,bool(REG))
 n=len(X);p=params
 if name=='none':q=np.zeros((n,8),int)
 else:
    typ,k=name.rsplit('_',1);k=int(k);rg=np.random.default_rng([NS,SPLIT,REG,781]);random=rg.random((n,8,2));v=qs.copy()
    if typ=='random':v=random
    if typ=='stayRequest':v[...,1]=-np.inf
    if typ=='forcedCurrent':v[...,0]=-np.inf
    if typ=='entropy':
        raw=X[:,:,0];v=np.stack([raw[...,3]+raw[...,4],raw[...,11:15].std(-1)],-1)
    if typ=='fixedType':v[...,1]=-np.inf
    if typ=='noContrast':v[...,1]*=.65
    ids=np.argsort(-v.max(-1),axis=-1,kind='stable')[:,:k];q=np.zeros((n,8),int);np.put_along_axis(q,ids,np.take_along_axis(v.argmax(-1)+1,ids,axis=1),axis=1)
 if EV=='lateQuery':
    valid=np.random.default_rng([NS,SPLIT,REG,782]).random(q.shape)>=.5;q=np.where(valid,q,0)
 a=np.take_along_axis(act,q[...,None],-1)[...,0]
 par=TH[np.arange(n)[:,None],np.arange(8),q,a];qcache[name]=par;return par
def task(group):
 arm,start,end,base_file=group;mode,p1,h,cad,rule,budget,par,th,mu=policy_info(arm)
 if par.startswith('query_'):coeff=querypars(par[6:])
 elif EV=='lateQuery' and (par=='mix'):coeff=querypars('joint_4')
 else:coeff=params[par]
 if arm in ('A_directRate','A_directHarm') and (D/f'thresholds_{REG}.json').exists():th=json.loads((D/f'thresholds_{REG}.json').read_text()).get(arm,th)
 sc=spec[EV];law=sc if sc in (1,2,3) else 0
 raw=np.empty((end-start,8,2,16),dtype='f4');tic=time.perf_counter()
 for i in range(start,end):
    for j in range(8):
        for k in range(2):
            out,log=nt.run(days[i,j,k],coeff[i,j],starts[i,j,k],mode,sc,p1,h,cad,mu,((i*8+j)*2+k+REG*530739),rule,budget,th,law)
            raw[i-start,j,k,:14]=out;raw[i-start,j,k,14:]=log[:2]
 return start,raw,(time.perf_counter()-tic)/(16*(end-start))
def worker(reg):
 nt.lib();nt.tables(reg)
def run_env(split,reg,env,arms,workers=5):
 configure_data(split,reg,env);n=len(days);pre=f'{split}_{reg}_{env}_'
 refpath=CACHE/(pre+'H0735.npy')
 if not refpath.exists():arms=['H0735']+[a for a in arms if a!='H0735']
 # Query allocations are computed before forking so every worker sees the same immutable schedule.
 for a in arms:
    par=policy_info(a)[6]
    if par.startswith('query_'):querypars(par[6:])
 if env=='lateQuery':querypars('joint_4')
 with mp.get_context('fork').Pool(workers,initializer=worker,initargs=(reg,)) as pool:
    for a in arms:
        dest=RESULT/(pre+a+'.npz')
        if dest.exists() and (a!='H0735' or refpath.exists()):continue
        ts=time.perf_counter();chunks=[(a,i,min(i+24,n),str(refpath)) for i in range(0,n,24)];array=np.empty((n,8,2,16),'f');tim=[]
        for i,x,dt in pool.imap_unordered(task,chunks,chunksize=1):array[i:i+len(x)]=x;tim.append(dt)
        if not np.all(np.isfinite(array)) or np.any(array[...,4]>0):raise ValueError((a,'physical constraint violation or invalid result'))
        if a=='H0735':np.save(refpath,array[...,6:14])
        if not np.allclose(array[...,0],array[...,6:14].mean(-1),atol=3e-5):raise ValueError('unmet balance')
        base=np.load(refpath,mmap_mode='r');harm=(array[...,6:14]-base).reshape(n,-1)
        sl=np.sort(harm,axis=-1);q=harm.shape[1]*.10;floor=int(q)
        tail=(sl[:,-floor:].sum(-1)+(q-floor)*sl[:,-floor-1])/q
        vals=np.c_[array[...,:6].mean((1,2)),(harm>.1).mean(-1),tail,array[...,14:].mean((1,2))]
        np.savez_compressed(dest,panels=vals,timing=np.asarray(tim),n=n)
        print(split,reg,env,a,n,round(time.perf_counter()-ts,2),round(float(vals[:,0].mean()),5),flush=True)
if __name__=='__main__':
 plan=sys.argv[1];args=json.loads(Path(plan).read_text())
 for split,reg,env,arms in args:run_env(split,reg,env,arms,int(os.environ.get('WORKERS',5)))
