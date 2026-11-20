"""Build an extension of the frozen rolling flow controller; keep old parameters as an exact special case."""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
def build():
    s = (ROOT/'original_dispatch.cpp').read_text()
    def replace(old, new):
        nonlocal s
        assert s.count(old) == 1, old
        s = s.replace(old, new)
    replace('void replay(', 'void replay_extended(')
    replace('const double*u=pars+3*a;', 'const double*u=pars+5*a;')
    replace('int deadline=min(H,left);', '''// Reserve time to energize an EV after a pilot change, priced by measured lag.
                    // The input is a case-local estimate, never the simulator's true lag.
                    double lag=u[3];
                    double age=t-int(r[0]);
                    double stale=age<3 || memory[i][0]<8 ? 1.0 : .45;
                    left=max(3,left-int(round(lag*stale)));
                    int deadline=min(H,left);''')
    replace('double duty=rem*min(1.0,double(H)/left);','''double duty=rem*min(1.0,double(H)/left);
                    eff=clamp(eff/(1.+.075*lag*stale),.24,1.);''')
    replace('double actual=min(allowed,r[6]*curve);','''if(u[4]>.5) {
                    // An alternate smooth response and piecewise-linear taper is used only on stress days.
                    curve=soc<=r[7]?1.:max(.08,(1-soc)/(1-r[7]));
                    double rise=.45*memory[i][1]+.30*memory[i][2]+.25*memory[i][3];
                    if(r[8]>0)allowed=min(commanded,.55*allowed+.45*rise);
                }
                double actual=min(allowed,r[6]*curve);''')
    replace('double total=0;int pilSum=0,ph[3]{};', 'double total=0;int pilSum=0,ph[3]{};')
    (ROOT/'dispatch_generated.cpp').write_text(s)
    out=ROOT/'dispatch.so'
    subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(ROOT/'dispatch_generated.cpp'),'-o',str(out)],check=True)
    return out

if __name__=='__main__':build()
