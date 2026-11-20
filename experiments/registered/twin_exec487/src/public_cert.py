"""Use an admissible prefix upper bound to certify a fast continuous dispatch. Fall back to flow on every failed certificate."""
from pathlib import Path
import os,sys,numpy as np,pandas as pd,ctypes as ct,subprocess
import native as nt,public_port,fleet_batch as f
R,D=nt.R,nt.D
def build():
    s=(R/'src/public.cpp').read_text()
    src=r'''
    bool cert=true;int64_t total=0,all=0;int left[MaxEV],eligible[MaxEV]{},perm[MaxEV];double candidate[MaxEV]{};
    int64_t room[3]{},amp_sum=0;
    for(int i=0;i<n;i++){left[i]=j[i].units;all+=left[i];room[j[i].phase]+=j[i].amp;amp_sum+=j[i].amp;}
    bool separate=amp_sum<=FeederCap*8*Q && *std::max_element(room,room+3)<=PhaseCap*8*Q;
    if(separate){
        for(int i=0;i<n;i++)for(int s=0;s<T&&left[i]>0;s++){int v=ord[s];if(w[v]<=0)break;if(v>=j[i].deadline)continue;
            int add=std::min(left[i],j[i].amp);left[i]-=add;if(v==0)pref[i]=double(add)/Q;}
    }else{
      for(int z=0;z<T;z++){
        int slot=ord[z];if(w[slot]<=0)break;
        for(int i=0;i<n;i++){perm[i]=i;eligible[i]+=slot<j[i].deadline;}
        std::stable_sort(perm,perm+n,[&](int l,int r){
            int64_t a=int64_t(j[l].deadline)*j[l].amp-left[l],b=int64_t(j[r].deadline)*j[r].amp-left[r];
            return a*j[r].amp < b*j[l].amp;});
        int rem=FeederCap*8*Q,pc[3]={PhaseCap*8*Q,PhaseCap*8*Q,PhaseCap*8*Q};int64_t possible[3]{};
        for(int k=0;k<n;k++){
            int i=perm[k];possible[j[i].phase]+=std::min(j[i].units,eligible[i]*j[i].amp);
            if(slot>=j[i].deadline)continue;int a=std::min({left[i],j[i].amp,pc[j[i].phase],rem});
            left[i]-=a;pc[j[i].phase]-=a;rem-=a;total+=a;if(slot==0)candidate[i]=double(a)/Q;
        }
        int64_t phbound=0;for(int k=0;k<3;k++)phbound+=std::min(possible[k],int64_t(z+1)*PhaseCap*8*Q);
        int64_t bound=std::min(phbound,int64_t(z+1)*FeederCap*8*Q);
        if(total!=bound){cert=false;break;}if(total==all)break;
      }
      if(cert)std::copy(candidate,candidate+n,pref);
    }
    if(separate||cert){} else
    '''
    key='if(n==1){';assert s.count(key)==1;s=s.replace(key,src+key)
    p=R/'src/public_cert.cpp';p.write_text(s);subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared','-I',str(R/'archive/src'),str(p),'-o',str(R/'src/public_cert.tmp.so')],check=True);(R/'src/public_cert.tmp.so').replace(R/'src/public_cert.so')
def init(reg):
 q=ct.CDLL(str(R/'src/public_cert.so'));nt.lib();nt.sol=q.replay_sensitivity;nt.sol.argtypes=[nt.fp,ct.c_int,nt.fp,ct.c_int,nt.fp,ct.c_int,ct.c_int,ct.c_int,ct.c_double,nt.ip,ct.c_int];nt.conf=q.configure;nt.conf.argtypes=[ct.c_int]*5+[ct.c_double,ct.c_ulonglong,ct.c_int];nt.load=q.load_tables;nt.load.argtypes=[nt.fp]*5;q.load_carbon.argtypes=[nt.fp,ct.c_int];q.load_carbon(MO,len(MO));nt.tables(reg)
def main():
 global MO
 build();z=pd.read_csv(next(D.glob('moer_*SCE*')));MO=np.ascontiguousarray(z[[f'f{i}' for i in range(1,13)]].to_numpy());base=f.policy_info
 def info(a):
    if a in ('ASAQC_cert','sustainMPC_cert'):return (30 if a=='ASAQC_cert' else 31,0,72,1,0,0,'uncorr',0.,1.)
    return base(a)
 f.policy_info=info;f.worker=init
 for reg in (0,1):f.run_env(3,reg,'legacy',['ASAQC_cert','sustainMPC_cert'],int(os.environ.get('WORKERS',3)))
 for reg,es in [(1,['live4','live14','wake4']),(0,['live4','live14','wake4','smooth','price','capacity','phase','missing','noise','earlyDemand','lateQuery','priceCapacity','phaseMissing'])]:
    for e in es:f.run_env(3,reg,e,['ASAQC_cert'],int(os.environ.get('WORKERS',3)))
if __name__=='__main__':main()
