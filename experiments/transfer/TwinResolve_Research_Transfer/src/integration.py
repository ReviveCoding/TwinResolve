"""D6. Directly insert models fitted on observed data into a disjoint closed-loop simulation."""
import argparse,ctypes,json,multiprocessing as mp,subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from common import ROOT,OUT,interval
from observed import sessions,bands,currents
from threadpoolctl import threadpool_limits
import bank as sim

H=['case','single','fused','abc'];P=['fixed','wall','hybrid']
def lookup(path):
    data=sessions(path);data=data[data.cut!='test'].copy()
    slot,hour=np.tile(np.arange(288),7),np.tile(np.arange(288)/12,7);dow=np.repeat(np.arange(7),288)
    grid=pd.DataFrame({'hour':hour,'sin':np.sin(hour*np.pi/12),'cos':np.cos(hour*np.pi/12),'dow':dow,'cut':'lookup','site':'counterfactual','duration':1.,'requested_energy (kWh)':1.,'claimed':True})
    vals=bands(pd.concat([data,grid],ignore_index=True),True)
    mapped=[]
    for method in ['strong_single','fused','abc']:
        stay=vals['duration'][method];ask=vals['requested_energy (kWh)'][method]
        mapped.append(np.column_stack([stay[:,:2].mean(1)/5,ask[:,1:].mean(1)]))
    return np.stack(mapped).reshape(3,7,288,2)
def physical_models():
    data=currents(return_windows=True)
    data=data[(data.period=='2019-05-01')&(data.site=='caltech')]
    obs=data[['i3','i4','i5']].to_numpy()
    prior=np.clip(2*obs[:,-1]-obs[:,-2],0,np.maximum(2,1.1*obs.max(1)))
    u=np.column_stack([obs/32,data.elapsed/300,data.Ah/50,prior/32])
    y=data.h1.to_numpy()/32
    # Augment Ridge coefficients to one common layout for native inference.
    c=[]
    for use in ['wall','hybrid']:
        pick=[0,1,2,3] if use=='wall' else list(range(6))
        m=Ridge(alpha=8).fit(u[:,pick], y if use=='wall' else y-prior/32)
        row=np.zeros(7);row[0]=m.intercept_;row[1+np.array(pick)]=m.coef_;c.append(row)
    return np.array(c)
def build_cross():
    root=ROOT/'src'
    s=(root/'dispatch_generated.cpp').read_text()
    def change(old,new):
        nonlocal s
        assert s.count(old)==1,old
        s=s.replace(old,new)
    s=s.replace('i*11','i*17').replace('11*i','17*i')
    change('void replay_extended(const double* rows,int n,const double* pars,int arms,double* output)',
           'void replay_cross(const double* rows,int n,const double* pars,int arms,const double* coef,double* output)')
    change('const double*u=pars+5*a;', 'const double*u=pars+7*a;int behavior=(int)u[5],physical=(int)u[6];double amps[MaxEV][3]{};')
    change('double rem=max(0.,r[4]*exp(u[1])-energy[i]);', '''double dwell=r[2],demand=r[4];
                    if(behavior){dwell=.75*dwell+.25*clamp(r[11+2*(behavior-1)],3.,180.);
                                 demand=.75*demand+.25*clamp(r[12+2*(behavior-1)],2.,72.);}
                    double rem=max(0.,demand*exp(u[1])-energy[i]);''')
    change('round(r[2]*exp(u[0]))','round(dwell*exp(u[0]))')
    change('double duty=rem*min(1.0,double(H)/left);','''if(physical && age>=3 && memory[i][0]>=8 && memory[i][0]==memory[i][1]){
                        double last=amps[i][0],prev=amps[i][1],prev2=amps[i][2];
                        double prior=clamp(2*last-prev,0.,max(2.,1.1*max(last,max(prev,prev2))));
                        double f[]={1.,prev2/32,prev/32,last/32,age*5/300.,energy[i]/.208/50,prior/32};
                        double pred=physical==2?prior/32:0.;
                        for(int z=0;z<7;z++)pred+=f[z]*coef[(physical-1)*7+z];
                        eff=.7*eff+.3*clamp(32*pred/memory[i][0],.24,1.);
                    }
                    double duty=rem*min(1.0,double(H)/left);''')
    change('energy[i]+=e;cost+=','amps[i][2]=amps[i][1]; amps[i][1]=amps[i][0]; amps[i][0]=e*12000/208.; energy[i]+=e;cost+=')
    (root/'dispatch_cross.cpp').write_text(s);so=root/'dispatch_cross.so'
    subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(root/'dispatch_cross.cpp'),'-o',str(so)],check=True)
def initialize(calf,table,coefs):
    global native,tab,coeff
    sim.init(calf);tab=table;coeff=np.ascontiguousarray(coefs,float)
    native=ctypes.CDLL(str(ROOT/'src/dispatch_cross.so'))
    ptr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    native.replay_cross.argtypes=[ptr,ctypes.c_int,ptr,ctypes.c_int,ptr,ptr];native.replay_cross.restype=None
def panel(g):
    total=np.zeros((4,3,6))
    for j in range(8):
        rng=np.random.default_rng([905817,g,j,0]);h,p=sim.REF[(8*g+j)%3];sh,sp=rng.integers(1,4,2);regime=(g+j)%3
        hist=[sim.fleet(rng,h,p,sh,sp,regime,False) for _ in range(7)]
        _,pars,_=sim.signals(rng,hist,False);theta=pars[0,1,4]
        params=np.ascontiguousarray([np.r_[theta,hv,pv] for hv in range(4) for pv in range(3)])
        for k in range(16):
            random=np.random.default_rng([905817,g,j,1,k]);rows=sim.fleet(random,h,p,sh,sp,regime,False)
            weekday=random.integers(0,7);slots=rows[:,0].astype(int)%288
            extras=tab[:,weekday,slots,:].transpose(1,0,2).reshape(8,6)
            rr=np.ascontiguousarray(np.column_stack([rows,extras]));out=np.empty((12,6))
            native.replay_cross(rr,len(rr),params,12,coeff,out)
            if j==0 and k==0:np.testing.assert_allclose(out[0],sim.replay(rows,[theta])[0],atol=1e-10)
            total+=out.reshape(4,3,6)
    return g,total/(8*16)
def run(args):
    lu=lookup(args.sessions);r=physical_models();np.savez(ROOT/'inputs/cross_models.npz',table=lu,coefficients=r)
    build_cross()
    with mp.get_context('fork').Pool(6,initializer=initialize,initargs=(args.calibration,lu,r)) as pool:
        results=np.stack([v for _,v in sorted(pool.imap_unordered(panel,range(64)))])
    assert results[:,:,:,4].max()==0
    rows=[]
    for i,h in enumerate(H):
        for j,p in enumerate(P):
            for k,z in enumerate(results[:,i,j]):rows.append([k,h,p,*z])
    d=pd.DataFrame(rows,columns=['panel','behavior','physics','unmet','cost','met_frac','peak','violations','solves'])
    d.to_csv(OUT/'D6_cross_panels.csv.gz',index=False)
    d.groupby(['behavior','physics']).mean(numeric_only=True).drop(columns='panel').to_csv(OUT/'D6_cross.csv')
    efforts=[]
    def pair(name,aa,bb):
        diff=bb-aa;efforts.append([name,*interval(diff[:,0]),*interval(-diff[:,1]),*interval(-diff[:,2])])
    for j,p in enumerate(P):
        pair('abc_vs_single__'+p,results[:,3,j],results[:,1,j]);pair('abc_vs_fused__'+p,results[:,3,j],results[:,2,j])
    pair('hybrid_vs_wall__abc',results[:,3,2],results[:,3,1])
    pair('full_vs_native',results[:,3,2],results[:,0,0])
    pair('interaction_ABC_single_by_hybrid_wall',results[:,3,2]-results[:,1,2],results[:,3,1]-results[:,1,1])
    pd.DataFrame(efforts,columns=['contrast','gain_kWh','lo','hi','cost_add','cost_lo','cost_hi','met_gain','met_lo','met_hi']).to_csv(OUT/'D6_contrasts.csv',index=False)
if __name__=='__main__':
    pa=argparse.ArgumentParser();pa.add_argument('--sessions',required=True);pa.add_argument('--calibration',required=True);args=pa.parse_args()
    with threadpool_limits(limits=1):run(args)
