from run_config import *
import ctypes, subprocess
import kernel as k
NP=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
IP=np.ctypeslib.ndpointer(dtype=np.int32,flags="C_CONTIGUOUS")
LIB={}
def compile_engine():
    for horizon in (4,6):
        src=k.render(horizon)
        def rep(old,new):
            nonlocal src
            assert src.count(old)==1,old
            src=src.replace(old,new)
        rep('extern "C" void check_plan', (ROOT/'src/intervention.hpp').read_text()+'\nextern "C" void check_plan')
        rep('for(int a=0;a<arms;a++){','first_slot=first;\n    for(int a=0;a<arms;a++){')
        rep('if(t-anchor>=3||event){','if(trajectory)for(int v=0;v<n;v++)trajectory[(t-first)*NW+v]=energy[v];\n            if(t-anchor>=3||event){')
        rep('schedules[i]);}', 'schedules[i]);}\n                if(!sllf_mode)emit_action(t,n,rows,u,energy,schedules,js,nj);')
        rep('double total=0;int pilSum=0,ph[3]{},bump=0;', 'double total=0,pilSum=0,ph[3]{};int bump=0;double smooth[NW]{};if(sllf_mode)smooth_laxity(t,n,rows,u,energy,smooth);')
        rep('int phase=int(r[10]);ph[phase]+=int(commanded);pilSum+=int(commanded);','if(sllf_mode)commanded=8*smooth[i];int phase=int(r[10]);ph[phase]+=commanded;pilSum+=commanded;')
        rep('if(pilSum>FeederCap*8||*max_element(ph,ph+3)>PhaseCap*8)', 'if(pilSum>FeederCap*8+1e-6||*max_element(ph,ph+3)>PhaseCap*8+1e-6)')
        rep('energy[i]+=e;cost+=', '''for(int z=0;z<HIST-1;z++){hp[i][z]=hp[i][z+1];hi[i][z]=hi[i][z+1];}
                hp[i][HIST-1]=commanded;
                bool missing=u[4]>.5 && (t+3*i)%11<3;hi[i][HIST-1]=missing?-1.:amps[i][0];
                if(!missing)prev_pht[i]+=std::min(24.,std::abs(amps[i][0]-commanded)<.75?std::max(amps[i][0],.5*(32.+commanded)):amps[i][0])/24.;
                energy[i]+=e;cost+=''' )
        p=ROOT/'build'/f'runner{horizon}.cpp';p.write_text(src)
        subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(p),'-o',str(p.with_suffix('.so'))],check=True)
def init():
    k.init()
    for h in (4,6):
        lib=ctypes.CDLL(str(ROOT/'build'/f'runner{h}.so'))
        lib.configure.argtypes=[NP,NP,NP,NP,NP,IP]+[ctypes.c_int]*5
        lib.replay_study.argtypes=[NP,ctypes.c_int,NP,ctypes.c_int,NP,NP]
        lib.replay_study.restype=lib.configure.restype=None;lib.event_count.restype=ctypes.c_int
        LIB[h]=lib
def design(rows,dow):
    aux=k.simulate.tab[:,dow,rows[:,0].astype(int)%288,:].transpose(1,0,2).reshape(len(rows),6)
    return np.ascontiguousarray(np.column_stack((rows,aux)),dtype='d')
def run(xs,pars,h,ref,mix,acts=(),limit=2,gap=6,mode=0):
    n=len(xs);start=int(xs[:,0].min());end=int(xs[:,1].max())
    tr=np.zeros((end-start,8));ss=np.zeros((8,32));moves=np.zeros((4,8))
    cmd=np.array(list(acts) or [0],dtype='i');o=np.empty(8+2*n)
    lib=LIB[h];lib.configure(ref,mix,tr,ss,moves,cmd,len(acts),limit,gap,mode,1)
    lib.replay_study(xs,n,np.ascontiguousarray(pars,dtype='d'),1,k.simulate.coef,o)
    return o,tr,ss,moves,int(lib.event_count())
if __name__=="__main__":compile_engine();init();print("compiled archives 4h/6h")
