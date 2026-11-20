"""Build a separate dispatch engine retaining the physical simulator unchanged."""
import ctypes
import sys
import subprocess
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'twin_integrated'
sys.path.insert(0,str(BASE/'src'))
import engine as e
import kernel as k
from trees import metrics

def compile_kernels():
    for horizon in (4,6):
        src=(BASE/'build'/f'runner{horizon}.cpp').read_text()
        changes={
           'void smooth_laxity(': (HERE/'expanded.hpp').read_text()+'\nvoid smooth_laxity(',
           'if(sllf_mode==2 && price(t)==36)':'if(sllf_mode==4 && price(t)!=9)target=std::min(target,double(price(t)==36?peak_limit:standard_limit));\n    if(sllf_mode==2 && price(t)==36)',
           'if(sllf_mode==2){':'if(sllf_mode==2||sllf_mode==4){',
           'if(sllf_mode)smooth_laxity':'if(sllf_mode==3)expanded(t,n,rows,u,energy,schedules,t-anchor,smooth);else if(sllf_mode)smooth_laxity',
           # sLLF overwrites the rolling schedule. Avoid a redundant flow solve on these arms.
           'if(t-anchor>=3||event){':'if((t-anchor>=3||event)&&(sllf_mode!=4)){',
           'int age0=t-int(rows[0]);':'if(sllf_mode==4)anchor=t; int age0=t-int(rows[0]);'
        }
        for before,after in changes.items():
            assert src.count(before)==1, before
            src=src.replace(before,after)
        name=HERE/f'expanded{horizon}.so'
        subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared','-x','c++','-','-o',str(name)],input=src,text=True,check=True)

def init():
    e.init()
    for h in (4,6):
        original=e.LIB[h]; lib=ctypes.CDLL(str(HERE/f'expanded{h}.so'))
        for name in ('configure','replay_study','event_count'):
            a,b=getattr(lib,name),getattr(original,name); a.argtypes=b.argtypes;a.restype=b.restype
        lib.set_limits.argtypes=[ctypes.c_int]*4;lib.set_limits.restype=None;e.LIB[h]=lib

def one(job):
    rows,params,dow,draw,arms=job
    xs=e.design(rows,int(dow));zeros=np.zeros((int(xs[:,1].max()-xs[:,0].min()),8))
    def run(i,rule,mode=0,limits=(0,0,8,8)):
        h=k.RULES[rule][0];e.LIB[h].set_limits(*limits)
        out=e.run(xs,k.spec(params[i],rule),h,zeros,zeros,limit=0,mode=mode)[0]
        return metrics(out,len(rows))
    mix_i,rule=[(0,'h4_price'),(0,'h6_price'),(1,'h6_price')][draw]
    refs=[run(0,'n4'),run(2,'n4'),run(3,'n4'),run(0,'n6'),run(0,'h6q6'),run(mix_i,rule),run(0,'n4',2)]
    trial=[]
    for family,c,m,p in arms:
        trial.append(run(mix_i,rule,3,(c,m,p,8)) if family=='expand' else run(0,'n4',4,(0,0,p,m)))
    return np.asarray(refs+trial)
