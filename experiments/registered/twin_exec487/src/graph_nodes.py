"""Reconstruct the candidate's donor, recipient and eight node histories at proposal time."""
from pathlib import Path
import ctypes as ct,sys,os,numpy as np,multiprocessing as mp,subprocess
import native as nt
from frozen import choose
from cohort import offer_starts
R,D=nt.R,nt.D
def build():
    s=(R/'src/dispatch.cpp').read_text();s=s.replace('double first_features[4][79]','double graph_rec[4][8][20]{};double first_features[4][79]')
    pattern='first_count=metadata[0];std::memcpy(first_features,fext,sizeof(fext));'
    append='''
                            std::memset(graph_rec,0,sizeof(graph_rec));
                            for(int z=0;z<metadata[0];z++){
                              const auto &c=choices[z];auto &batch=graph_rec[z];
                              for(int jj=0;jj<nj;jj++){
                                auto &v=js[jj];int id=v.id;if(id>=8)continue;double *p=batch[id];
                                p[0]=1;p[1]=v.phase;p[2]=(id==js[c.from].id);p[3]=(id==js[c.to].id);
                                p[4]=v.deadline/72.;p[5]=v.units/100.;p[6]=v.amp/4.;p[7]=debt[id]/4.;
                                int start=int(rows[11*id]);for(int h=0;h<4;h++){
                                  int ix=t-4+h;if(ix>=start){p[8+2*h]=pil[id][ix]/4.;p[9+2*h]=meter[id][ix]/4.;}}
                                double exposure=0.,supply=0.;int k=0;
                                for(int ix=t-1;ix>=start&&k<4;ix--){if(pil[id][ix]>0){batch[id][19-k]=meter[id][ix]/std::max(.2,pil[id][ix]);k++;}}
                              }
                            }
    '''
    assert s.count(pattern)==1;s=s.replace(pattern,pattern+append)
    s+='\nextern "C" void get_nodes(double*p){std::memcpy(p,graph_rec,sizeof(graph_rec));}'
    src=R/'src/nodes.cpp';src.write_text(s);subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared','-I',str(R/'archive/src'),str(src),'-o',str(R/'src/nodes.so')],check=True)
def init(r):
 global gs
 q=ct.CDLL(str(R/'src/nodes.so'));nt.lib();nt.sol=q.replay_sensitivity;nt.sol.argtypes=[nt.fp,ct.c_int,nt.fp,ct.c_int,nt.fp,ct.c_int,ct.c_int,ct.c_int,ct.c_double,nt.ip,ct.c_int]
 nt.conf=q.configure;nt.conf.argtypes=[ct.c_int]*5+[ct.c_double,ct.c_ulonglong,ct.c_int];nt.load=q.load_tables;nt.load.argtypes=[nt.fp]*5
 nt.features=q.get_features;nt.features.argtypes=[nt.fp];nt.features.restype=ct.c_int
 gs=q.get_nodes;gs.argtypes=[nt.fp];nt.tables(r)
def generate(i):
 out=[];feat=[]
 for j in range(8):
  for k in range(2):
   nt.run(days[i,j,k],pars['mix'][i,j],starts[i,j,k],6,0,0,72,1,1.,(i*8+j)*2+k,99,1,0.,0,-1)
   f=np.zeros((4,79));n=nt.features(f);nodes=np.zeros((4,8,20));gs(nodes);out.extend(nodes[:n]);feat.extend(f[:n])
 return np.array(out,'f2').reshape(-1,8,20),np.array(feat,'f4').reshape(-1,79)
def collect(s,r):
 global days,pars,starts
 z=np.load(D/f'cohort_{s}_{r}.npz');days=z['day'];starts=offer_starts(s,r,len(days));pars=choose(s,r)
 with mp.get_context('fork').Pool(3,initializer=init,initargs=(r,)) as pool:arr=list(pool.imap(generate,range(len(days)),chunksize=4))
 nodes=np.concatenate([a for a,b in arr]);xf=np.concatenate([b for a,b in arr]);archive=np.load(D/f'candidate_{s}_{r}.npz')
 # Cadence changed from the archived training collector. Align by deterministic observable feature keys, never targets.
 import hashlib
 def key(f):return hashlib.blake2b(f.tobytes(),digest_size=12).digest()
 occurrence={key(row):i for i,row in enumerate(archive['x'])};pairs=np.array([(j,occurrence[key(f)]) for j,f in enumerate(xf) if key(f) in occurrence],dtype=int).reshape(-1,2)
 np.savez_compressed(D/f'graph_{s}_{r}.npz',nodes=nodes[pairs[:,0]],idx=pairs[:,1]);print(s,r,len(nodes),len(pairs),flush=True)
if __name__=='__main__':
 build()
 for s,r in [(0,0),(2,0),(0,1),(2,1)]:collect(s,r)
