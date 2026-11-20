"""Exact joint allocation of deferred integer quanta within a finite three-slot recovery menu and 32 scenarios."""
from pathlib import Path
import numpy as np,ctypes as ct,subprocess,sys,os
import native as nt, fleet_batch as f,grouped_fleet as g
R,D=nt.R,nt.D
def build():
 s=(R/'src/dispatch.cpp').read_text()
 key='if(rule==99)v='
 extra=r'''
 if(rule>=40&&rule<=44){
    const Job &don=js[tr.from],&rec=js[tr.to];
    const int move=__builtin_popcount((unsigned)tr.mask);
    double paired=max(0.,gain_pred(ft))-max(0.,harm_pred(ft));int successful=0;double netloss=0;
    for(int z=0;z<32;z++){
       const double* draw=demand_draws[z];int owed[MaxEV]{},max_rates[MaxEV]{},recovery[MaxEV][3]{};
       int shared[3]={FeederCap,FeederCap,FeederCap},phcap[3][3];for(auto &row:phcap)std::fill(row,row+3,PhaseCap);
       double score0=0,score1=0;int totalowed=0;
       for(int i=0;i<nj;i++){
          const Job &u=js[i];const int id=u.id;
          int change=(id==don.id?move:(id==rec.id?-move:0));int debt0=rule==42?0:debt[id];
          owed[i]=max(0,debt0+change);totalowed+=owed[i];
          int dl=max(0,int(round(u.deadline*draw[1]))-1);
          double rho=clamp(draw[2],.50,1.0);if(rule==41){int old=clamp(int(round(memory[id][0]/8)),0,4),m=clamp(int(round(lastmeter[id]/8)),0,4);rho*=clamp(table[1][old][m][u.amp]/(8*u.amp),.30,1.);}
          max_rates[i]=max(1,int(round(u.amp*rho)));
          // The same future assignment protects every other car's prior planned service.
          for(int k=0;k<3;k++){
             int used=(k<dl)?min(max_rates[i],schedules[id][k]):0;
             shared[k]-=used;phcap[u.phase][k]-=used;
             recovery[i][k]=(k<dl)?max(0,max_rates[i]-used):0;
          }
          double risk=std::max(0.,u.units*draw[0]-dl*max_rates[i]);
          score0+=risk+0.15*std::max(0.,double(debt0));
          score1+=std::max(0.,risk+change)+.15*std::max(0.,double(debt0+change));
       }
       if(rule==44){netloss+=score0-score1;continue;}
       if(rule==43){
          int good=1;
          for(int i=0;i<nj;i++)if(owed[i]){
             int can=0;for(int k=0;k<3;k++)can+=std::max(0,std::min({recovery[i][k],shared[k],phcap[js[i].phase][k]}));
             good&=can>=owed[i];
          }
          successful+=good;
       }else{
          int offset=1+nj,feed=offset+9,sink=feed+3;Graph gr(sink+1);
          for(int i=0;i<nj;i++)if(owed[i]){gr.add(0,1+i,owed[i]);for(int k=0;k<3;k++)gr.add(1+i,offset+k*3+js[i].phase,recovery[i][k]);}
          for(int k=0;k<3;k++){for(int ph=0;ph<3;ph++)gr.add(offset+k*3+ph,feed+k,std::max(0,phcap[ph][k]));gr.add(feed+k,sink,std::max(0,shared[k]));}
          successful+=gr.push(0,sink)==totalowed;
       }
    }
    if(rule==44)v=netloss/32.;
    else if(successful>=29)v=paired;
 }
 '''
 s=s.replace(key,extra+key)
 old='if(inc>0){debt[i]++;executed++;}else if(inc<0 && rule!=4 && debt[i]>0){debt[i]--;reclaimed++;}'
 s=s.replace(old,'if(rule>=40&&rule<=44){if(rule==42)debt[i]=0;debt[i]+=inc;executed+=(inc>0);reclaimed+=(inc<0);}else '+old)
 p=R/'src/repair.cpp';p.write_text(s);subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC','-I',str(R/'archive/src'),str(p),'-o',str(R/'src/repair.tmp.so')],check=True);(R/'src/repair.tmp.so').replace(R/'src/repair.so')
def init(r):
 q=ct.CDLL(str(R/'src/repair.so'));nt.lib();nt.sol=q.replay_sensitivity;nt.sol.argtypes=[nt.fp,ct.c_int,nt.fp,ct.c_int,nt.fp,ct.c_int,ct.c_int,ct.c_int,ct.c_double,nt.ip,ct.c_int];nt.conf=q.configure;nt.conf.argtypes=[ct.c_int]*5+[ct.c_double,ct.c_ulonglong,ct.c_int];nt.load=q.load_tables;nt.load.argtypes=[nt.fp]*5;nt.tables(r);g.reset=q.clear_cache;g.reset.argtypes=[];g.reset.restype=None
def main():
 build();base=f.policy_info;items=['statExact','lstmExact','resetDebt','independentRepair','finiteDiff']
 def info(a):
    if a.startswith('Repair_'):
        code=items.index(a[7:]);ps=list(base('P1T' if code==1 else 'P0T'));ps[4]=40+code;return tuple(ps)
    return base(a)
 f.policy_info=info;g.initialize=init
 for e in ['legacy','phase']:g.run(3,0,e,['Repair_'+v for v in items],int(os.environ.get('WORKERS',3)))
if __name__=='__main__':main()
