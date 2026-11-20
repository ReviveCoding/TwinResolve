import sys,ctypes,itertools,subprocess,collections
import numpy as np,pandas as pd
from sklearn.neighbors import NearestNeighbors
from setup_kernel import ROOT,OLD
sys.path.insert(0,str(OLD/'src'))
import control,bank
from original_experiment import allocate
from score import ci
def main(cal):
    dest=ROOT/'cache/acquisition';dest.mkdir(exist_ok=True);bank.NS=71392407
    for split,n in [('confirmation',64),('stress',32)]:bank.run(split,n,cal,3,dest)
    so=ROOT/'cache/allocate.so';subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(ROOT/'src/acquisition.cpp'),'-o',str(so)],check=True)
    lib=ctypes.CDLL(str(so));dptr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS');iptr=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    lib.evalsets.argtypes=[dptr,iptr,ctypes.c_int,ctypes.c_int,dptr];lib.evalsets.restype=None
    sets=np.ascontiguousarray([a for a in itertools.product(range(3),repeat=8) if np.count_nonzero(a)<=4],np.int32);size=(sets!=0).sum(1);empty=np.flatnonzero(size==0)[0];single=np.flatnonzero(size==1)
    train=control.read('train',OLD/'banks');gx=train['x'].reshape(-1,3,train['x'].shape[-1]);scale=np.maximum(gx[:,0].std(0),1e-4)
    nn=NearestNeighbors(n_neighbors=16).fit(gx[:,0]/scale)
    outputs=collections.defaultdict(list);costs=collections.defaultdict(list);queries=collections.defaultdict(list);audit=[]
    for seed in control.SEEDS:
        model=control.train(train,seed);post,_=model
        dh=np.stack([m.predict(gx[:,j]).reshape(len(gx),4,2)[:,:,0] for j,m in enumerate(post)],1)
        for part in ['confirmation','stress']:
            data=control.read(part,dest);X=data['x'];Y=data['y'][:,:,:,1,:,:];n=len(X);pre=nn.kneighbors(X[:,:,0].reshape(n*8,-1)/scale,return_distance=False).reshape(n,8,16)
            selected0,visible0,ac0=control.view_and_action(model,X,0.)
            actual=np.stack([m.predict(X[:,:,j].reshape(n*8,-1)).reshape(n,8,4,2)[:,:,:,0] for j,m in enumerate(post)],2)
            sample=collections.defaultdict(list)
            for g in range(n):
                rng=np.random.default_rng([913,seed,g,int(part=='stress')])
                pick=pre[g][np.arange(8)[None,:],rng.integers(16,size=(6,8))]
                values=actual[g][None,:,0,None,:]+dh[pick]-dh[pick][:,:,0,None,:];V=np.zeros(len(sets))
                lib.evalsets(np.ascontiguousarray(values),sets,len(sets),6,V)
                order=single[np.argsort(-V[single],kind='stable')]
                def ext(i,up):
                    compatible=((sets==sets[i])|(sets[i]==0)).all(1)&(size<=up)
                    which=np.flatnonzero(compatible);return which[np.argmax(V[which])]
                for B in [0,1,2,4]:
                    seli=sets[empty].copy()
                    for ix in order:
                        if np.count_nonzero(seli)==B or V[ix]<=V[empty]+1e-10:break
                        pos=np.flatnonzero(sets[ix])[0]
                        if not seli[pos]:seli[pos]=sets[ix,pos]
                    greedy=empty
                    for b in range(B):greedy=ext(greedy,b+1)
                    look=ext(empty,min(2,B))
                    for b in range(2,B):look=ext(look,b+1)
                    pool=np.flatnonzero(size<=B);exact=pool[np.argmax(V[pool])]
                    chosen={'independent':seli,'greedy':sets[greedy],'pair_lookahead':sets[look],'enumerated':sets[exact]}
                    if B==4:chosen['prior_v2']=visible0[g]
                    for name,v in chosen.items():
                        avail_cases=[('ontime',v)]
                        if name=='enumerated' and B==4:
                            u=rng.random(8); avail_cases += [('50pct',np.where(u<.5,v,0)),('90pct',np.where(u<.9,v,0)),('blinded',np.zeros(8,int))]
                        for timing,view in avail_cases:
                            ac=allocate(actual[g,np.arange(8),view],8);assert (control.UNITS[ac].sum()<=8 and np.count_nonzero(v)<=B)
                            real=Y[g,np.arange(8),view,ac].mean(0);base=Y[g,np.arange(8),0,4].mean(0)
                            same=Y[g,np.arange(8),view,np.choose(ac,[0,4,4,3])].mean(0)
                            sample[B,name,timing].append([base[0]-real[0],real[1]-base[1],same[0]-real[0],np.count_nonzero(v),np.count_nonzero(view),real[0],real[4]])
            for key,rows in sample.items():outputs[part,*key].append(np.array(rows))
    out=[]
    for key,lst in outputs.items():
        y=np.mean(lst,axis=0);out.append([*key,len(y),*ci(y[:,0]),*ci(y[:,1]),*ci(y[:,2]),*y[:,3:6].mean(0),y[:,6].max()])
    pd.DataFrame(out,columns='split budget policy arrival panels gain_uniform lo hi cost_uniform cost_lo cost_hi gain_matched matched_lo matched_hi requested available unmet violations'.split()).to_csv(ROOT/'results/acquisition.csv',index=False)
    diff=[]
    for part in ['confirmation','stress']:
        for B in [1,2,4]:
            x=np.mean(outputs[part,B,'enumerated','ontime'],0)
            for ref in ['independent','greedy','pair_lookahead']+(['prior_v2'] if B==4 else []):
                v=np.mean(outputs[part,B,ref,'ontime'],0);diff.append([part,B,ref,*ci(v[:,5]-x[:,5])])
    pd.DataFrame(diff,columns='split budget reference enumeration_gain lo hi'.split()).to_csv(ROOT/'results/acquisition_paired.csv',index=False)
if __name__=='__main__':main(sys.argv[1])
