"""Apply a timestamped forecast update only at or after receipt, with continuous within-slot lag."""
import ctypes
import subprocess
import numpy as np
import kernel as k

def init():
    global LIB
    k.init();LIB={}
    for h in [4,6]:
        src=k.render(h)
        # The first 17 original columns remain unaltered; the last three hold a scheduled update.
        src=src.replace("17*","20*").replace("i*17","i*20").replace("pars+19*a","pars+20*a")
        assert "17*" not in src and "i*17" not in src
        old="double dwell=r[2],demand=r[4];"
        src=src.replace(old,old+" if(u[19]>.5 && t-int(r[0])>=r[17]){dwell=r[18];demand=r[19];}")
        old2="double intensity=r[4]/max(.01,r[2]*r[5]*208./12000.);"
        assert src.count(old2)==1
        src=src.replace(old2,"double intensity=demand/max(.01,dwell*r[5]*208./12000.);")
        pattern="t==int(rows[20*i+1]));"
        assert src.count(pattern)==1
        src=src.replace(pattern,"t==int(rows[20*i+1]) || (u[19]>.5 && rows[20*i+17]>0 && t==int(rows[20*i]+rows[20*i+17]) && t<int(rows[20*i+1])));")
        path=k.ROOT/"build"/f"field{h}.so"
        subprocess.run(["g++","-std=c++17","-O3","-shared","-fPIC","-x","c++","-","-o",str(path)],input=src,text=True,check=True)
        lib=ctypes.CDLL(str(path));lib.replay_study.argtypes=k.LIB[h].replay_study.argtypes;lib.replay_study.restype=None;LIB[h]=lib

def field_score(xs,theta,rule,dow,update=None):
    h=k.RULES[rule][0]
    aux=k.simulate.tab[:,dow,xs[:,0].astype(int)%288,:].transpose(1,0,2).reshape(len(xs),6)
    signal=np.zeros((len(xs),3)) if update is None else update
    pars=np.ascontiguousarray([k.spec(theta,rule)+[float(update is not None)]],dtype=float)
    rows=np.ascontiguousarray(np.column_stack([xs,aux,signal]));out=np.empty((1,8+2*len(rows)))
    LIB[h].replay_study(rows,len(xs),pars,1,k.simulate.coef,out)
    return out[0]
