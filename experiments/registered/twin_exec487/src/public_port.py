"""Solve published linear charging priorities with a common phase/feeder model; quantize only emitted commands."""
from pathlib import Path
import numpy as np,subprocess,pandas as pd,json,sys,os,ctypes as ct,multiprocessing as mp,time
import native as nt
import fleet_batch as fleet
R,D,O=nt.R,nt.D,nt.O
def build():
    s=(R/'src/dispatch.cpp').read_text()
    pos='Outcome plan_uncached(const Job*j,int n,int t){'
    func=r'''
double carbon[288*32][12]{};int ncarbon=0;
Outcome public_flow(const Job*j,int n,int t){
    Outcome out;
    int T=0;for(int i=0;i<n;i++)T=max(T,j[i].deadline);
    T=max(1,min(T,mode==31?12:72)); const int Q=256;
    double w[72]{};int ord[72],first[MaxEV];double pref[MaxEV]{};
    // QC weights use the original horizon of the longest participating departure. Positive scale does not affect its allocation.
    int mrow=(int)((seed0/2*288+t)%(std::max(1,ncarbon)));
    for(int v=0;v<T;v++){ord[v]=v;w[v]=mode==30?double(T-v)/T:.03-.03085*carbon[mrow][v];}
    std::stable_sort(ord,ord+T,[&](int a,int b){return w[a]>w[b];});
    if(n==1){
       int demand=j[0].units,lim=std::min({j[0].amp,PhaseCap*8*Q,FeederCap*8*Q});
       for(int si=0;si<T&&demand>0;si++){int v=ord[si];if(v>=j[0].deadline||w[v]<=0)continue;int take=std::min(demand,lim);demand-=take;if(v==0)pref[0]=double(take)/Q;}
    } else {
       int ph=1+n,gp=ph+3*T,sink=gp+T;Graph g(sink+1);int sink_edge[72];
       for(int i=0;i<n;i++){
           g.add(0,i+1,j[i].units);first[i]=-1;
           for(int u=std::min(T,j[i].deadline)-1;u>=0;u--){int z=g.add(i+1,ph+3*u+j[i].phase,j[i].amp);if(!u)first[i]=z;}
       }
       for(int u=0;u<T;u++){for(int k=0;k<3;k++)g.add(ph+3*u+k,gp+u,PhaseCap*8*Q);sink_edge[u]=g.add(gp+u,sink,0);}
       for(int z=0;z<T;z++){
           int u=ord[z];if(w[u]<=0)break;
           g.cap[sink_edge[u]]=FeederCap*8*Q;g.push(0,sink);
       }
       for(int i=0;i<n;i++)if(first[i]>=0)pref[i]=double(g.cap[first[i]^1])/Q;
    }
    int pp[3]{},tot=0;
    while(tot<FeederCap){
       int best=-1;double val=0;
       for(int i=0;i<n;i++){int x=out.steps[j[i].id][0];
           if((x+1)*8*Q>std::min(j[i].amp,j[i].units)||pp[j[i].phase]>=PhaseCap)continue;
           double d=2*(pref[i]/8-x)-1.;if(d>val){val=d;best=i;}
       }
       if(best<0)break;
       out.steps[j[best].id][0]++;pp[j[best].phase]++;tot++;
    }return out;
}
'''
    s=s.replace(pos,func+pos+'\nif(mode==30||mode==31)return public_flow(j,n,t);')
    anchor='double rem=max(0.,r[4]*exp(u[1])-observed[i]);'
    s=s.replace(anchor,'''if(mode==30||mode==31){
        double rem=std::max(0.,r[4]-observed[i]);int left=std::max(1,int(std::round(r[2]))-(t-int(r[0])));
        if(rem>.025)js[nj++]={i,std::min(72,left),int(std::round(rem/(.208/12)*256)),int(std::round(r[5]*256)),int(r[10])};
        continue;
    }
    '''+anchor)
    s+='\nextern "C" void load_carbon(double*p,int n){ncarbon=std::min(n,288*32);std::memcpy(carbon,p,ncarbon*12*sizeof(double));}'
    p=R/'src/public.cpp';p.write_text(s);subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared','-I',str(R/'archive/src'),str(p),'-o',str(R/'src/public.tmp.so')],check=True);(R/'src/public.tmp.so').replace(R/'src/public.so')
def init(r):
 q=ct.CDLL(str(R/'src/public.so'));nt.lib();nt.sol=q.replay_sensitivity;nt.sol.argtypes=[nt.fp,ct.c_int,nt.fp,ct.c_int,nt.fp,ct.c_int,ct.c_int,ct.c_int,ct.c_double,nt.ip,ct.c_int]
 nt.conf=q.configure;nt.conf.argtypes=[ct.c_int]*5+[ct.c_double,ct.c_ulonglong,ct.c_int];nt.load=q.load_tables;nt.load.argtypes=[nt.fp]*5
 q.load_carbon.argtypes=[nt.fp,ct.c_int];q.load_carbon(MO,len(MO));nt.tables(r)
def main():
 global MO
 build();z=pd.read_csv(next(D.glob('moer_*SCE*')));MO=np.ascontiguousarray(z[[f'f{i}' for i in range(1,13)]].to_numpy())
 base=fleet.policy_info
 def info(a):
    if a in ('ASAQC_lp','sustainMPC_lp'):return (30 if a=='ASAQC_lp' else 31,0,72,1,0,0,'uncorr',0.,1.)
    return base(a)
 fleet.policy_info=info;fleet.worker=init
 for reg in [0,1]:
    fleet.run_env(3,reg,'legacy',['ASAQC_lp','sustainMPC_lp'],int(os.environ.get('WORKERS',4)))
 for reg,es in [(1,['live4','live14','wake4']),(0,['live4','live14','wake4','smooth','price','capacity','phase','missing','noise','earlyDemand','lateQuery','priceCapacity','phaseMissing'])]:
    for e in es:fleet.run_env(3,reg,e,['ASAQC_lp'],int(os.environ.get('WORKERS',4)))
if __name__=='__main__':main()
