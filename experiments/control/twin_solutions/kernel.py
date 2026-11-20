"""Compile the archived TwinResolve kernel with separate observable quota features and fractional lag."""
import ctypes
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
BASE = Path(os.environ.get("TWIN_BASE",ROOT.parent/"twin_complete")).resolve()
sys.path.insert(0,str(BASE/"src"))
import simulate
from setup_kernel import OLD
CAL = Path(os.environ.get("TWIN_CAL",ROOT.parent/"twin_experiment/evidence/simulation_calibration.csv")).resolve()
ARCH = Path(os.environ.get("TWIN_MENU_PROJECT",ROOT.parent/"twin_next_source/archive/TwinResolve_Experiments")).resolve()
DATA=ROOT/"data"

QUOTA = """
                    double planned_hours=u[15];
                    int mode=int(u[17]);
                    if(mode!=0){
                        double demand_rate=rem/max(.10,left*r[5]*208./12000.*eff);
                        double urgency=clamp((demand_rate-.72)/.42,-1.,1.);
                        double current_price=price(t)==9?1.:(price(t)==36?-1.:0.);
                        double use=0.; int connected=0;
                        for(int k=0;k<n;k++) if(t>=int(rows[17*k])&&t<int(rows[17*k+1])){
                            use+=memory[k][0]; connected++;
                        }
                        double room=clamp((.70-use/(8.*FeederCap))/.45,-1.,1.);
                        if(connected>=6) room=max(-1.,room-.30);
                        double uptake=0.;
                        if(age>=3 && memory[i][0]>=8 && memory[i][0]==memory[i][1])
                            uptake=clamp((amps[i][0]/memory[i][0]-.70)/.30,-1.,1.);
                        double s=0.;
                        if(mode==1)s=urgency;
                        if(mode==2)s=current_price;
                        if(mode==3)s=room;
                        if(mode==4)s=.45*urgency+.35*current_price+.20*room;
                        if(mode==5)s=.40*urgency+.25*current_price+.20*room+.15*uptake;
                        planned_hours=clamp(planned_hours+u[16]*s,2.,8.);
                    }
                    if(u[18]>.5 && rem<=2.0 && rem>.025){
                        deadline=min(deadline,6);
                        planned_hours=max(planned_hours,double(left)/12.);
                    }
                    double duty=rem*min(1.,12.*planned_hours/left);
"""

def render(h):
    original=(BASE/"src/continuity_kernel.cpp").read_text()
    replacements={
        "pars+15*a":"pars+19*a",
        "int schedules[MaxEV][3]{},anchor":"double first_cmd[MaxEV]{}; int schedules[MaxEV][3]{},anchor",
        "int phase=int(r[10]);ph[phase]":"if(t==int(r[0]))first_cmd[i]=commanded; int phase=int(r[10]);ph[phase]",
        "double*o=output+(8+n)*a;":"double*o=output+(8+2*n)*a; for(int v=0;v<n;v++)o[8+n+v]=first_cmd[v];",
        "double duty=rem*min(1.0,double(H)/left);":QUOTA,
        "for(int k=1;k<=int(r[8]);k++)allowed=min(allowed,memory[i][k]);":"""
                int whole=min(3,max(0,int(r[8])));
                for(int k=1;k<=whole;k++)allowed=min(allowed,memory[i][k]);
                double fraction=clamp(r[8]-whole,0.,1.);
                if(fraction>0 && whole<3) allowed=(1.-fraction)*allowed+fraction*min(allowed,memory[i][whole+1]);"""
    }
    for before,after in replacements.items():
        assert original.count(before)==1
        original=original.replace(before,after)
    return original.replace("H=48,",f"H={12*h},")

def build():
    (ROOT/"build").mkdir(exist_ok=True)
    DATA.mkdir(exist_ok=True)
    for h in [4,6]:
        code=render(h)
        subprocess.run(["g++","-std=c++17","-O3","-shared","-fPIC","-x","c++","-","-o",str(ROOT/"build"/f"window{h}.so")],input=code,text=True,check=True)


def init():
    global LIB
    simulate.init(str(CAL))
    signature=simulate.lib.replay_study.argtypes
    LIB={}
    for h in [4,6]:
        lib=ctypes.CDLL(str(ROOT/"build"/f"window{h}.so"))
        lib.replay_study.argtypes=signature
        lib.replay_study.restype=None
        LIB[h]=lib


def schedules():
    rules={}
    for h in [4,6]:
        rules[f"n{h}"]=(h,False,h,0,0,0)
        for q in [4,5,5.5,6]:
            rules[f"h{h}q{q:g}"]=(h,True,q,0,0,0)
        for tag,mode in [("urg",1),("price",2),("room",3),("mix",4),("uptake",5)]:
            rules[f"h{h}_{tag}"]=(h,True,5.5,2,mode,0)
        rules[f"h{h}_finish"]=(h,True,5.5,2,5,1)
    return rules


RULES=schedules()
def score(rows,pars,dow,h):
    aux=simulate.tab[:,dow,rows[:,0].astype(int)%288,:].transpose(1,0,2).reshape(len(rows),6)
    design=np.ascontiguousarray(np.column_stack((rows,aux)))
    out=np.empty((len(pars),8+2*len(rows)))
    LIB[h].replay_study(design,len(rows),np.ascontiguousarray(pars,dtype=float),len(pars),simulate.coef,out)
    return out


def spec(theta,rule):
    _,tariff,q,amplitude,mode,finish=RULES[rule]
    price=(.40,.94,1.35) if tariff else (1.,1.,1.)
    return [*theta, int(tariff),0,0,*theta[:2],0,*price,0,q,amplitude,mode,finish]
