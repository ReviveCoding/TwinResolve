"""Paired per-vehicle changes and post-horizon energy cuts, using the original physical transition."""
import argparse,ctypes,sys,multiprocessing as mp,subprocess
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('upstream',type=Path);p.add_argument('sample',type=Path);p.add_argument('out',type=Path);p.add_argument('--workers',type=int,default=4);p.add_argument('--full-train-only',action='store_true')
args=p.parse_args();src=args.upstream/'src';sys.path.insert(0,str(src))
import bank
libpath=args.out/'detail.so'
def build():
    s=(src/'dispatch_generated.cpp').read_text()
    def replace(old,new):
        nonlocal s
        assert s.count(old)==1,old
        s=s.replace(old,new)
    replace('void replay_extended(', 'void replay_detail(')
    replace('const double*u=pars+5*a;', 'const double*u=pars+6*a;')
    replace('anchor=t;Job js[MaxEV];int nj=0;', '''anchor=t;Job js[MaxEV];int nj=0;
        double dutyExtra[MaxEV]{}, due[MaxEV]{}, remain[MaxEV]{}, ideal[MaxEV]{}; bool active[MaxEV]{};
        if(u[5]>.5){
          for(int j=0;j<n;j++){const double*r=rows+11*j;if(t<int(r[0])||t>=int(r[1]))continue;
            active[j]=true;double age=t-r[0];double stale=age<3||memory[j][0]<8?1.:.45;
            due[j]=max(3,max(3,int(round(r[2]*exp(u[0])))-int(age))-int(round(u[3]*stale)));
            remain[j]=max(0.,r[4]*exp(u[1])-energy[j]);
            ideal[j]=remain[j]*min(1.,double(H)/due[j]);}
          for(int v=0;v<n;v++) if(active[v] && due[v]>H){
            for(int phase=-1;phase<3;phase++){double owed=0,planned=0;
              for(int j=0;j<n;j++)if(active[j]&&due[j]<=due[v]&&(phase<0||int(rows[11*j+10])==phase)){
                owed+=remain[j];planned+=ideal[j]+dutyExtra[j];}
              double required=max(0.,owed-(due[v]-H)*Quantum*(phase<0?FeederCap:PhaseCap));
              double missing=max(0.,required-planned),spare=max(0.,owed-planned);
              if(spare>1e-9 && missing>1e-9)for(int j=0;j<n;j++)if(active[j]&&due[j]<=due[v]&&(phase<0||int(rows[11*j+10])==phase)){
                dutyExtra[j]+=min(1.,missing/spare)*max(0.,remain[j]-ideal[j]-dutyExtra[j]);}
            }
          }
        }''')
    replace('double duty=rem*min(1.0,double(H)/left);','double duty=rem*min(1.0,double(H)/left)+dutyExtra[i];')
    replace('double*o=output+6*a;', 'double*o=output+(6+n)*a;for(int j=0;j<n;j++)o[6+j]=max(0.,rows[11*j+3]-energy[j]);')
    cpp=libpath.with_suffix('.cpp');cpp.write_text(s)
    subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(cpp),'-o',str(libpath)],check=True)
def init():
    global lib
    bank.init(args.sample);lib=ctypes.CDLL(str(libpath.resolve()))
    ptr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    lib.replay_detail.argtypes=[ptr,ctypes.c_int,ptr,ctypes.c_int,ptr];lib.replay_detail.restype=None
def task(tpl):
    split,g=tpl;train=split=='train';stress=split=='stress';ns=48156613 if train else 84220673
    z=bank.SPLITS[split];f=8 if train else 16
    results=[]
    for j in range(8):
        rng=np.random.default_rng([ns,z,g,j,0]);options=bank.ID if train else bank.REF
        h,p=options[(8*g+j)%len(options)];sh,sp=rng.integers(1,4,2);reg=(g+j)%3
        hist=[bank.fleet(rng,h,p,sh,sp,reg,stress) for _ in range(7)]
        x,params,_=bank.signals(rng,hist,stress)
        # Only the revised head is needed. All views and seven strengths remain individually addressable.
        pp=params[:,1,:,:].reshape(-1,5)
        modes=[0] if train else [0,1]
        pp=np.concatenate([np.column_stack([pp,np.full(len(pp),mode)]) for mode in modes])
        uniq,inv=np.unique(pp.round(10),axis=0,return_inverse=True);uniq=np.ascontiguousarray(uniq)
        vals=[]
        for k in range(f):
            day=bank.fleet(np.random.default_rng([ns,z,g,j,1,k]),h,p,sh,sp,reg,stress)
            raw=np.empty((len(uniq),14))
            lib.replay_detail(np.ascontiguousarray(day),8,uniq,len(uniq),raw)
            if g==0 and j==0 and k==0:np.testing.assert_allclose(raw[inv][0,:6],bank.replay(day,[params[0,1,0]])[0],atol=2e-9)
            vals.append(raw[inv].reshape(len(modes),3,7,14))
        a=np.stack(vals)
        gap=a[:,0,:,:,6:]; gain=gap[:,0,0,None,None,:]-gap
        changed=abs(gain)>1e-8
        # Simulator caps delivered energy at the fixed per-vehicle reference, so gap change equals energy change.
        stats=np.stack([changed.mean((0,3)),np.maximum(gain,0).mean((0,3)),np.maximum(-gain,0).mean((0,3))],axis=-1)
        if train and not args.full_train_only:results.append([stats]);continue
        results.append([stats,a[...,6:].astype('float32'),a[...,:6].mean(0)])
    order=np.random.default_rng([ns,z,g,99]).permutation(8)
    return g,[np.stack([results[j][i] for j in order]) for i in range(len(results[0]))]
def main():
    args.out.mkdir(parents=True,exist_ok=True);build()
    with mp.get_context('fork').Pool(args.workers,initializer=init) as pool:
        for split,n in ([('train',256)] if args.full_train_only else [('train',256),('confirmation',128),('stress',32)]):
            vals=sorted(pool.imap_unordered(task,[(split,g) for g in range(n)]))
            arr=[np.stack([v[1][i] for v in vals]) for i in range(len(vals[0][1]))]
            np.savez_compressed(args.out/(split+'.npz'),**dict(zip(['stats','gaps','outcomes'],arr)))
            print(split,n,flush=True)
if __name__=='__main__':main()
