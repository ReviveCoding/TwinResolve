"""Instrument the frozen dispatch kernel. All new measurements are appended to the legacy outputs."""
from pathlib import Path
import os, subprocess
ROOT=Path(__file__).resolve().parents[1]
OLD=Path(os.environ.get('TWIN_PRIOR',ROOT/'cache/TwinResolve_Research_Transfer'))
def build():
    s=(OLD/'src/dispatch_cross.cpp').read_text()
    def change(a,b):
        nonlocal s
        assert s.count(a)==1,a
        s=s.replace(a,b)
    change('void replay_cross(', 'void replay_study(')
    change('const double*u=pars+7*a;int behavior=(int)u[5],physical=(int)u[6];',
           'const double*u=pars+11*a;int behavior=(int)u[10],physical=(int)u[6],pulse=(int)u[7];double probeSum=0,pulseCmd=0;int probeN=0;')
    change('double rem=max(0.,demand*exp(u[1])-energy[i]);',
           '''double intensity=r[4]/max(.01,r[2]*r[5]*208./12000.);
                    bool enable=u[5]<0.5 || intensity>=.55;
                    double rem=max(0.,demand*exp(enable?u[1]:u[9])-energy[i]);''')
    change('round(dwell*exp(u[0]))','round(dwell*exp(enable?u[0]:u[8]))')
    change('double duty=rem*min(1.0,double(H)/left);',
           'if(pulse==2 && i==0 && age>=6 && probeN)eff=.70*eff+.30*clamp(probeSum/probeN,.24,1.);\n                    double duty=rem*min(1.0,double(H)/left);')
    change('double total=0;int pilSum=0,ph[3]{};',
           '''double total=0;int pilSum=0,ph[3]{},bump=0;
            int age0=t-int(rows[0]); if(pulse && age0>=3 && age0<=5 && t<int(rows[1])){
                int load=0,line=0; for(int v=0;v<n;v++)if(t>=int(rows[17*v]) && t<int(rows[17*v+1])){
                    int cmd=schedules[v][t-anchor];load+=cmd;if(int(rows[17*v+10])==int(rows[10]))line+=cmd;}
                int current=schedules[0][t-anchor];if(load<FeederCap && line<PhaseCap && (current+1)*8<=rows[5]){
                    bump=1;pulseCmd+=Quantum;}
            }''')
    change('double commanded=8*schedules[i][t-anchor];','double commanded=8*(schedules[i][t-anchor]+(i==0?bump:0));')
    change('energy[i]+=e;cost+=','if(i==0 && bump){probeSum+=e*12000./208./commanded;probeN++;} energy[i]+=e;cost+=')
    change('double*o=output+6*a;', 'double*o=output+(8+n)*a;for(int v=0;v<n;v++)o[8+v]=energy[v];o[6]=pulseCmd;o[7]=probeN;')
    fn=ROOT/'src/dispatch_study.cpp';fn.write_text(s)
    subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared',str(fn),'-o',str(ROOT/'cache/study.so')],check=True)
if __name__=='__main__':build()
