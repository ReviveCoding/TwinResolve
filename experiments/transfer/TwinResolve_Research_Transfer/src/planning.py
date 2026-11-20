"""T6-T7. Scenario dispatch and endogenous response, using independent site-day draws."""
import itertools,json
import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF,WhiteKernel
from threadpoolctl import threadpool_limits
from common import OUT,interval
TARIFF=np.array([.12,.10,.12,.18,.36,.28])
def supply(size,seed):
    r=np.random.default_rng(seed);x=r.uniform(-1,1,(size,3))
    shape=np.array([0,.3,.88,.97,.40,0])
    base_s=(14+2*x[:,0,None])*shape
    base_d=np.array([12,16,20,22,25,16])[None,:]+x[:,1,None]*3
    corr=np.exp(-abs(np.arange(6)[:,None]-np.arange(6))/1.35)
    solar=np.maximum(0,(base_s+(3*np.sin(2*x[:,2,None])+1.5*x[:,0,None])*shape+
                         r.multivariate_normal(np.zeros(6),corr*5,size)*shape))
    demand=np.maximum(2,base_d+2*x[:,1,None]**2+1.5*np.sin(x[:,0,None]*2.1)+r.multivariate_normal(np.zeros(6),corr*8,size))
    return x,base_d-base_s,demand-solar
charges=np.array(list(itertools.product([-1,0,1],repeat=6)))*4
storage=8+np.cumsum(charges,axis=1)
valid=(charges.sum(1)==0)&(storage.min(1)>=0)&(storage.max(1)<=16)
charges=charges[valid];storage=storage[valid]
grid_flow=np.where(charges>0,charges/.92,charges*.92)
pref,keys=np.unique(charges[:,:2],axis=0,return_inverse=True)
GRID=22.
def metrics(net):
    net=net[:,None,:]+grid_flow[None,:,:]
    imp=np.clip(net,0,GRID)
    short=np.maximum(net-GRID,0).sum(-1);curt=np.maximum(-net,0).sum(-1)
    bill=(imp*TARIFF).sum(-1);peak=imp.max(-1);through=np.broadcast_to(np.abs(charges).sum(-1),bill.shape)
    obj=bill+2.0*short+.13*peak+.018*through
    assert np.min(imp)>=0 and np.max(imp)<=GRID
    return np.stack([obj,bill,short,curt,peak,through],-1)
def prefix_plan(scenarios):
    objective=metrics(scenarios)[:,:,0]
    return int(np.argmin([objective[:,keys==i].min(1).mean() for i in range(len(pref))]))
def choose_actual(m,prefix):
    avail=np.where(keys==prefix)[0];return m[avail[np.argmin(m[avail,0])]]
def grid():
    xt,bt,yt=supply(500,195010);xd,bd,yd=supply(100,195011);xh,bh,yh=supply(512,195012)
    gp=GaussianProcessRegressor(kernel=RBF([.85,.85,.85])+WhiteKernel(.75),optimizer=None,alpha=.005,normalize_y=True).fit(xt,yt-bt)
    dm=bd+gp.predict(xd);hm=bh+gp.predict(xh)
    errors=yd-dm;errors-=errors.mean(0)
    # Representative correlated six-hour forecast errors fixed using development days.
    order=np.argsort(errors@np.array([1,1,1,1,1.5,1.5]))
    draws=errors[order[np.rint(np.linspace(0,len(order)-1,11)).astype(int)]]
    empty=np.flatnonzero(np.all(charges==0,axis=1))[0];rows=[]
    for i,(pred,truth,base) in enumerate(zip(hm,yh,bh)):
        m=metrics(truth[None,:])[0]
        for method,val in [('no_storage',m[empty]),('fixed_physics_point',choose_actual(m,prefix_plan(base[None,:]))),
                            ('gp_point',choose_actual(m,prefix_plan(pred[None,:]))),('gp_scenario',choose_actual(m,prefix_plan(pred+draws))),
                            ('perfect_path',m[m[:,0].argmin()])]:
            rows.append([i,method,*val,0])
    d=pd.DataFrame(rows,columns=['day','method','objective','energy_bill','short_kWh','curtail_kWh','peak_kW','throughput_kWh','violations'])
    d.to_csv(OUT/'T6_days.csv.gz',index=False)
    s=d.groupby('method').mean(numeric_only=True).drop(columns='day');s['q95_objective']=d.groupby('method').objective.quantile(.95)
    s.to_csv(OUT/'T6_grid.csv')
    e=[]
    for c in ['gp_point','no_storage','fixed_physics_point','perfect_path']:
        t=d[d.method=='gp_scenario'];b=d[d.method==c]
        for k in ['objective','energy_bill','short_kWh','curtail_kWh','peak_kW']:
            e.append([c,k,*interval(b[k].to_numpy()-t[k].to_numpy())])
    pd.DataFrame(e,columns=['baseline','metric','reduction','lo','hi']).to_csv(OUT/'T6_paired.csv',index=False)
    return {'gp_MAE':float(abs(hm-yh).mean()),'uncorrected_MAE':float(abs(bh-yh).mean()),'scenarios':len(draws),'schedules':len(charges),'prefixes':len(pref),'soc_min':int(storage.min()),'soc_max':int(storage.max()),'terminal_soc_kWh':8}

def game_days(n,seed):
    rng=np.random.default_rng(seed)
    # Quantities are per cohort of four vehicles. Private inconvenience is not a leader input.
    need=np.column_stack([rng.uniform(49,70,n),rng.uniform(46,72,n)])
    costs=rng.uniform([.23,.10],[.68,.38],size=(n,2))
    flow=np.maximum(5,rng.normal([17,20,20,19,22,21], [3,4,4,4,3,3],(n,6)))
    return need,costs,flow
def clearing(need,flow):
    total=len(need);states=np.empty((total,3,3,2)); bills=np.empty((total,3,3))
    for a,b in itertools.product(range(3),repeat=2):
        dl=np.array([3+a,4+b]);remain=need.copy();bill=np.zeros(total)
        for t in range(6):
            avail=flow[:,t].copy()
            if dl[0]==dl[1]:
                if t<dl[0]:
                    used=np.minimum(1,avail/np.maximum(remain.sum(1),1e-9))[:,None]*remain
                    remain-=used;bill+=used.sum(1)*TARIFF[t]
            else:
                for pick in np.argsort(dl,kind='stable'):
                    if t<dl[pick]:
                        used=np.minimum(avail,remain[:,pick]);avail-=used;remain[:,pick]-=used;bill+=used*TARIFF[t]
        states[:,a,b]=need-remain;bills[:,a,b]=bill
    return states,bills
GRID_REBATE=[0.,.15,.35,.65,.95]
TYPES=[(x,y) for x,y in itertools.product(GRID_REBATE,repeat=2) if 8*(x+y)<=8+1e-10]
def game_eval(spec):
    need,c,flow=spec;n=len(c); idx=np.arange(n);states,bills=clearing(need,flow);res={}
    A=np.arange(3)[None,:,None];B=np.arange(3)[None,None,:]
    for pa,pb in TYPES:
        uB=.34*states[...,1]+4*(pb*B-c[:,1,None,None]*B**2)
        respB=uB.argmax(2)
        uA=.34*states[...,0]+4*(pa*A-c[:,0,None,None]*A**2)
        UA=np.take_along_axis(uA,respB[...,None],axis=2)[:,:,0]
        a=UA.argmax(1);b=respB[idx,a]
        served=states[idx,a,b]; short=need-served
        payout=4*(a*pa+b*pb);bill=bills[idx,a,b]
        operator=1.25*short.sum(1)+bill+payout
        regret=np.maximum(uB[idx,a].max(1)-uB[idx,a,b],UA.max(1)-UA[idx,a])
        assert np.all(payout<=8+1e-8) and np.max(regret)<1e-10 and np.min(short)>-1e-7
        res[(pa,pb)]=np.column_stack([operator,short.sum(1),payout,bill,short[:,0],short[:,1],a,b,regret])
    return res
def game():
    t=game_eval(game_days(500,784101));d=game_eval(game_days(100,784102));h=game_eval(game_days(512,784103))
    def best(arms):return min(arms,key=lambda k:(t[k][:,0].mean(),d[k][:,0].mean(),sum(k),k))
    locked={'no_rebate':(0.,0.),'uniform':best([x for x in TYPES if x[0]==x[1]]),'targeted':best(TYPES)}
    cols=['objective','short_kWh','payout','bill','short_group_A','short_group_B','extension_A_hours','extension_B_hours','max_follower_regret']
    run=[]
    for name,k in locked.items():
        for i,r in enumerate(h[k]):run.append([i,name,*k,*r])
    table=pd.DataFrame(run,columns=['day','method','rate_A','rate_B',*cols])
    table.to_csv(OUT/'T7_days.csv.gz',index=False);table.groupby('method').mean(numeric_only=True).drop(columns='day').to_csv(OUT/'T7_game.csv')
    e=[]
    for ca,cb in [('targeted','uniform'),('targeted','no_rebate'),('uniform','no_rebate')]:
        a=h[locked[ca]];b=h[locked[cb]]
        for j,name in enumerate(cols):e.append([ca,cb,name,*interval(b[:,j]-a[:,j])])
    pd.DataFrame(e,columns=['method','baseline','metric','reduction','lo','hi']).to_csv(OUT/'T7_paired.csv',index=False)
    return dict(locked=locked,feasible_contracts=len(TYPES),guaranteed_budget_USD=8,max_observed_payout=float(table.payout.max()),max_regret=float(table.max_follower_regret.max()))
if __name__=='__main__':
    with threadpool_limits(limits=1):(OUT/'planning_audit.json').write_text(json.dumps(dict(grid=grid(),game=game()),indent=2))
