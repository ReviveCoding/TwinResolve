"""Compile trained recurrent graph policies and verify inference against PyTorch before deployment."""
from pathlib import Path
import numpy as np,ctypes as ct,subprocess,json,sys,os,multiprocessing as mp
import native as nt, fleet_batch as f, grouped_fleet as g
R,D=nt.R,nt.D
def build():
 s=(R/'src/nodes.cpp').read_text().replace('if(forcepick>=-1&&rule==99&&checks==1)', 'if((rule>=30&&rule<=39)||(forcepick>=-1&&rule==99&&checks==1))')
 off=s.index('double first_features[4][79]')
 s=s[:off]+r'''
 double NN[6][428]{};
 double sigmoid0(double v){return 1/(1+std::exp(-v));}
 double graph_score(const double nodes[8][20],int kind,double *out){
   double hidd[8][6]{},flat[24]{},hidden[8]{};
   const double*w=NN[std::min(5,kind)];
   int active[8]{},p[8]{},don=0,rec=0,na=0;
   for(int ev=0;ev<8;ev++){
       const double *x=nodes[ev];if(x[0]<.5)continue;active[na++]=ev;p[ev]=int(x[1]);if(x[2]>.5)don=ev;if(x[3]>.5)rec=ev;
       double hv[4]{},cv[4]{},all[8]{};
       if(kind==5){
           for(int z=0;z<4;z++){double t=w[152+z];for(int c=0;c<3;c++)for(int k=0;k<2;k++){int u=k+2;double val=c==0?x[8+2*u]:c==1?x[9+2*u]:x[16+u];t+=w[128+z*6+c*2+k]*val;}hv[z]=std::tanh(t);}
       }else for(int k=0;k<4;k++){
           double in[3]={x[8+2*k],x[9+2*k],x[16+k]},gate[16];
           for(int z=0;z<16;z++){double t=w[112+z];for(int c=0;c<3;c++)t+=w[z*3+c]*in[c];for(int c=0;c<4;c++)t+=w[48+z*4+c]*hv[c];gate[z]=t;}
           for(int z=0;z<4;z++){cv[z]=sigmoid0(gate[4+z])*cv[z]+sigmoid0(gate[z])*std::tanh(gate[8+z]);hv[z]=sigmoid0(gate[12+z])*std::tanh(cv[z]);}
       }
       for(int z=0;z<4;z++){all[z]=hv[z];all[4+z]=x[4+z];}
       for(int z=0;z<6;z++){double t=w[204+z];for(int c=0;c<8;c++)t+=w[156+z*8+c]*all[c];hidd[ev][z]=std::tanh(t);}
   }
   if(kind==2&&na>0){int v=p[active[0]];for(int i=0;i+1<na;i++)p[active[i]]=p[active[i+1]];p[active[na-1]]=v;}
   for(int z=0;z<6;z++){flat[z]=hidd[don][z];flat[6+z]=hidd[rec][z];
       for(int k=0;k<na;k++){int ev=active[k];if(kind!=0&&kind!=3&&kind!=5&&p[ev]==p[rec])flat[12+z]+=hidd[ev][z]/4.;if(kind!=4)flat[18+z]+=hidd[ev][z]/8.;}}
   for(int z=0;z<8;z++){double t=w[402+z];for(int c=0;c<24;c++)t+=w[210+24*z+c]*flat[c];hidden[z]=std::tanh(t);}
   for(int z=0;z<2;z++){double t=w[426+z]-2;for(int k=0;k<8;k++)t+=w[410+z*8+k]*hidden[k];out[z]=std::log1p(std::exp(t));}
   return out[0]-out[1];
 }
 '''+s[off:]
 anchor='if(rule==99)v='
 s=s.replace(anchor,r'''if(rule>=30&&rule<40){double bh[2];v=graph_score(graph_rec[c],std::min(5,rule-30),bh);} 
 if(rule==99)v=''')
 s+='\nextern "C" void set_network(const double *p){std::memcpy(NN,p,sizeof(NN));}\nextern "C" void forward_net(const double*p,int k,double*out){graph_score(reinterpret_cast<const double(*)[20]>(p),k,out);}'
 p=R/'src/graph_dispatch.cpp';p.write_text(s);subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC','-I',str(R/'archive/src'),str(p),'-o',str(R/'src/gnn.tmp.so')],check=True);(R/'src/gnn.tmp.so').replace(R/'src/gnn.so')
def init(r):
 q=ct.CDLL(str(R/'src/gnn.so'));nt.lib();nt.sol=q.replay_sensitivity;nt.sol.argtypes=[nt.fp,ct.c_int,nt.fp,ct.c_int,nt.fp,ct.c_int,ct.c_int,ct.c_int,ct.c_double,nt.ip,ct.c_int]
 nt.conf=q.configure;nt.conf.argtypes=[ct.c_int]*5+[ct.c_double,ct.c_ulonglong,ct.c_int];nt.load=q.load_tables;nt.load.argtypes=[nt.fp]*5;nt.tables(r)
 q.set_network.argtypes=[nt.fp];q.set_network(np.ascontiguousarray(np.load(D/f'gnn_{r}.npy'),'d'))
 g.reset=q.clear_cache;g.reset.argtypes=[];g.reset.restype=None
def main():
 build();prior=f.policy_info
 def info(a):
    if a=='FULLneural':
        pars=list(prior('FULL'));pars[4]=31;return tuple(pars)
    if a.startswith('GraphNet_'):
        methods=['set','graph','shuffle','noPhase','noFeeder','tcnSet'];pars=list(prior('P0T'));pars[4]=30+methods.index(a[9:]);return tuple(pars)
    return prior(a)
 f.policy_info=info;g.initialize=init
 w=int(os.environ.get('WORKERS',3))
 for r,e in [(0,'legacy'),(1,'legacy'),(0,'phase')]:
    names=['FULLneural']+(['GraphNet_'+a for a in ['set','graph','shuffle','noPhase','noFeeder','tcnSet']] if r==0 else [])
    g.run(3,r,e,names,w)
def verify():
 results=[]
 for r in (0,1):
    q=ct.CDLL(str(R/'src/gnn.so'));q.set_network.argtypes=[nt.fp];q.set_network(np.ascontiguousarray(np.load(D/f'gnn_{r}.npy'),'d'));q.forward_net.argtypes=[nt.fp,ct.c_int,nt.fp]
    x=np.load(D/f'graph_2_{r}.npz')['nodes'][:96].astype('d')
    for k in range(6):
        label=D/f'gnncheck_{r}_{k}.npy'
        if label.exists():
            y=np.empty((len(x),2));ref=np.load(label)
            for j,v in enumerate(x):q.forward_net(v,k,y[j])
            delta=np.max(abs(y-ref));assert delta<1e-5,(r,k,delta);results.append([r,k,float(delta)])
 (nt.O/'graph_native_checks.json').write_text(json.dumps(results))
if __name__=='__main__':main();verify()
