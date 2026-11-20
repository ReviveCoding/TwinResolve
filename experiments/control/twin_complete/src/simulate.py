"""Paired fleet replay; one support history is shared by all arms and independently generated futures."""
import argparse,ctypes,itertools,os,sys,copy,multiprocessing as mp
from pathlib import Path
import numpy as np
from setup_kernel import ROOT,OLD
sys.path.insert(0,str(OLD/'src'))
import bank
from common import ROOT as PRIOR
NS=752863901
SPLITS={'fit':(0,96,4),'tune':(1,48,8),'test':(2,128,16),'stress':(3,64,8)}
FACTORS=list(itertools.product(('ind','pair'),(.5,.8),(0,1),(0,1)))
def label(f):
    coupling,q,gate,phys=f
    return f'{coupling}_q{int(q*100)}_g{gate}_p{phys}'
ARMS=['none','uniform','h_only','p_only','legacy_switch','old_abc','prefix_only','pulse_blind','pulse_read','perfect_forecast']+[label(f) for f in FACTORS]
def init(cal):
    global lib,tab,coef
    bank.init(cal);lib=ctypes.CDLL(str(ROOT/'cache/study.so'))
    ptr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    lib.replay_study.argtypes=[ptr,ctypes.c_int,ptr,ctypes.c_int,ptr,ptr];lib.replay_study.restype=None
    with np.load(PRIOR/'inputs/cross_models.npz') as z:tab=z['table'];coef=np.ascontiguousarray(z['coefficients'])
def theta_params(support,pars,stress):
    base=pars[0,1,4].copy()
    def row(t,gate=0,phys=0,pulse=0,old=0):
        return [*t[:5],gate,phys,pulse,*base[:2],old]
    null=base.copy();null[:4]=0
    h=base.copy();h[2:4]=0
    p=base.copy();p[:2]=0
    # Source control returns long vs half updates on exactly the same support.
    arms=[row(null),row(base),row(h),row(p),row(pars[0,0,4]),row(base,old=3),row(base,phys=2),row(base,pulse=1),row(base,pulse=2),row(null)]
    lt=np.log((support[:,1]-support[:,0])/support[:,2]);ld=np.log(support[:,3]/support[:,4])
    for coupling,q,g,phys in FACTORS:
        rate=ld-lt if coupling=='pair' else (ld[:,None]-lt[None,:]).ravel()
        qrate=np.quantile(rate,q);med=np.median(ld);new=base.copy()
        new[:2]=np.clip(.5170001133166202*np.array([med-qrate,med]),[-.7,-.6],[.6,.6])
        arms.append(row(new,gate=g,phys=2*phys))
    return np.ascontiguousarray(arms,float)
def score(rows,pars,dow):
    aux=tab[:,dow,rows[:,0].astype(int)%288,:].transpose(1,0,2).reshape(len(rows),6)
    r=np.ascontiguousarray(np.column_stack((rows,aux)))
    pars=np.ascontiguousarray(pars);out=np.empty((len(pars),8+len(r)))
    lib.replay_study(r,len(r),pars,len(pars),coef,out)
    return out
def panel(item):
    part,g=item;code,_,draws=SPLITS[part];stress=part=='stress'
    vals=[]; histories=[];cases=[];ubs=[];regional=[];v2=[];sig=[]
    for j in range(8):
        rng=np.random.default_rng([NS,code,g,j,0]);opts=bank.REF if part in ('test','stress') else bank.ID
        h,p=opts[(g*8+j)%len(opts)];sh,sp=rng.integers(1,4,2);reg=(g+j)%3
        hist=[bank.fleet(rng,h,p,sh,sp,reg,stress) for _ in range(7)]
        rc=copy.deepcopy(rng);full=np.concatenate(hist);support=full[rc.permutation(len(full))[:6]]
        x,pars,_=bank.signals(rng,hist,stress);histories.append(x);cases.append([h,p,sh,sp,reg])
        params=theta_params(support,pars,stress)
        vpars,idx=np.unique(pars[:,:, :, :].reshape(-1,5).round(10),axis=0,return_inverse=True)
        yy=0;days=[];bound=[];vec=[];sigs=[]
        for k in range(draws):
            rr=np.random.default_rng([NS,code,g,j,1,k]);rows=bank.fleet(rr,h,p,sh,sp,reg,stress);dow=rr.integers(7)
            out=score(rows,params,dow)
            # Clairvoyant demand and residence are evaluated only as a diagnostic.
            oracle=rows.copy();oracle[:,2]=oracle[:,1]-oracle[:,0];oracle[:,4]=oracle[:,3]
            out[9]=score(oracle,params[9:10],dow)[0]
            y=bank.replay(rows,vpars)[idx].reshape(3,2,7,6);yy+=y
            np.testing.assert_allclose(out[1,:6],y[0,1,4],atol=1e-7)
            demand=rows[:,3];gap=demand[None,:]-out[:,8:]
            if not np.allclose(gap.mean(1),out[:,0],atol=1e-7) or np.min(gap)<-1e-6 or np.max(out[:,4])!=0:raise ValueError('Energy or capacity invariant failed')
            # Exact shared-demand extrema within prespecified sensitivity band. Endpoints are hypothetical.
            e0=out[1,8:];e1=out[:,8:];lo=.8*demand;hi=1.2*demand
            ga=np.minimum(lo,e1)-np.minimum(lo,e0);gb=np.minimum(hi,e1)-np.minimum(hi,e0)
            extra=np.column_stack([np.maximum(gap,0).max(1),np.maximum(e1-e0,0).mean(1),np.maximum(e0-e1,0).mean(1),np.minimum(ga,gb).mean(1),np.maximum(ga,gb).mean(1)])
            vec.append(np.concatenate([out[:,:8],extra],axis=1))
            if k==0:
                from ceiling import bound_kwh
                maxkw=bound_kwh(rows)
                if maxkw+1e-5<out[:,8:].sum(1).max():raise ValueError('Upper bound below feasible supply')
                bound.append([demand.mean(),out[1,8:].mean(),maxkw/8,out[9,8:].mean()])
            # Group-level shared exogenous driver/physical states; only scores and marginals are distributed.
            sigs.append([np.mean(rows[:,1]-rows[:,0]),np.mean(rows[:,3])])
        vals.append(np.mean(vec,axis=0));v2.append(yy/draws);ubs.append(bound[0]);sig.append(np.mean(sigs,axis=0))
    return g,(vals,histories,cases,ubs,v2,sig)
def main(part,cal,w):
    _,count,_=SPLITS[part]
    with mp.get_context('fork').Pool(w,initializer=init,initargs=(cal,)) as pool:rows=sorted(pool.imap_unordered(panel,[(part,g) for g in range(count)]))
    out={name:np.asarray([r[1][i] for r in rows]) for i,name in enumerate(['metrics','x','meta','headroom','v2_y','descriptive'])}
    np.savez_compressed(ROOT/'inputs'/f'{part}.npz',**out)
    print('generated',part,count,'panels',flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('stages',nargs='+');a.add_argument('--cal',required=True);a.add_argument('--workers',type=int,default=4);o=a.parse_args()
    for part in o.stages:main(part,o.cal,o.workers)
