"""Cross-check integer flow against independently assembled SciPy/HiGHS MILPs."""
from pathlib import Path
import ctypes,json
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import csr_matrix
from experiment import compile_native,SIMLIB,ROOT

def audit():
    compile_native();native=ctypes.CDLL(str(SIMLIB))
    ptr=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    native.check_plan.argtypes=[ptr,ctypes.c_int,ctypes.c_int,ptr]
    rng=np.random.default_rng(193);errors=[]
    for number in range(64):
        n=int(rng.integers(2,9));t=int(rng.integers(60,250));H=int(rng.integers(4,19))
        spec=np.stack([rng.integers(1,H+1,n),rng.integers(1,28,n),rng.integers(1,5,n),rng.integers(0,3,n)],axis=1).astype(np.int32)
        out=np.zeros(2+3*n,dtype=np.int32);native.check_plan(spec,n,t,out)
        hrs=(t+np.arange(H))%288//12;prices=np.where((hrs>=16)&(hrs<21),36,np.where((hrs>=10)&(hrs<15),9,18))
        rows=[];upper=[]
        for i in range(n):
            a=np.zeros((n,H));a[i]=1;rows.append(a.ravel());upper.append(spec[i,1])
        for b in range(H):
            a=np.zeros((n,H));a[:,b]=1;rows.append(a.ravel());upper.append(8)
            for ph in range(3):
                a=np.zeros((n,H));a[spec[:,3]==ph,b]=1;rows.append(a.ravel());upper.append(4)
        bounds=np.where(np.arange(H)[None,:]<spec[:,0,None],spec[:,2,None],0).ravel()
        lim=LinearConstraint(csr_matrix(rows),-np.inf,upper)
        vals=np.tile(prices,n);penalty=10000
        f=milp(vals-penalty,integrality=np.ones(n*H),bounds=Bounds(0,bounds),constraints=lim,options={'mip_rel_gap':0})
        z=np.rint(f.x);flow=int(z.sum());cost=int(z@vals)
        if [flow,cost]!=out[:2].tolist():errors.append([number,flow,cost,*out[:2].tolist()])
        first=out[2:].reshape(n,3)
        assert (first.sum(axis=0)<=8).all() and all((first[spec[:,3]==p].sum(axis=0)<=4).all() for p in range(3))
    result={'small_horizon_independent_integer_programmes':64,'flow_and_tariff_mismatches':errors,'first_three_slots_feasible':True}
    (ROOT/'results/solver_validation.json').write_text(json.dumps(result,indent=2))
    assert not errors,errors
if __name__=='__main__':audit()
