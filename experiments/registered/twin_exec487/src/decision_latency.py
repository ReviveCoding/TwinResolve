"""Measure actual per-decision CPU wall time and the full-policy outputs on the sampled complete implementation."""
import ctypes as ct,subprocess,json
import numpy as np,pandas as pd
import native as nt,integrated as it,fleet_batch as f,grouped_fleet as g
R,D,O=nt.R,nt.D,nt.O
def main():
 text=(R/'src/integrated_cpp.cc').read_text();trigger='if(t-anchor>=cadence||event){';end='double total=0;int pilSum=0,ph[3]{};'
 assert text.count(trigger)==text.count(end)==1
 text='#include <chrono>\n#include <vector>\nstatic thread_local std::vector<double> tick_latency;\n'+text.replace(trigger,'auto tick_start=std::chrono::steady_clock::now();bool replanning=t-anchor>=cadence||event; if(replanning){').replace(end,'if(replanning){tick_latency.push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-tick_start).count());}\n'+end)
 text+='\nextern "C" int pop_latency(double *dest,int n){int m=std::min(n,int(tick_latency.size()));std::copy(tick_latency.begin(),tick_latency.begin()+m,dest);tick_latency.clear();return m;}\n'
 p=R/'src/measured.cc';p.write_text(text);so=R/'src/measured.so';subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared','-I',str(R/'archive/src'),str(p),'-o',str(so)],check=True)
 lib=ct.CDLL(str(so));lib.pop_latency.argtypes=[nt.fp,ct.c_int];lib.pop_latency.restype=ct.c_int
 rows=[];selections=json.load(open(D/'native_independent_selection.json'))
 for r in (0,1):
    f.configure_data(3,r,'legacy');nt.lib();nt.sol=lib.replay_sensitivity;nt.sol.argtypes=[nt.fp,ct.c_int,nt.fp,ct.c_int,nt.fp,ct.c_int,ct.c_int,ct.c_int,ct.c_double,nt.ip,ct.c_int];nt.conf=lib.configure;nt.conf.argtypes=[ct.c_int]*5+[ct.c_double,ct.c_ulonglong,ct.c_int];nt.load=lib.load_tables;nt.load.argtypes=[nt.fp]*5;nt.tables(r)
    lib.set_five_min_margin.argtypes=[nt.fp];lib.set_five_min_margin(np.ascontiguousarray(np.load(D/'five_min_margin.npy'),'d'));lib.set_network.argtypes=[nt.fp];lib.set_network(np.ascontiguousarray(np.load(D/f'gnn_{r}.npy'),'d'));par=it.coeff(r)['par'];lib.clear_cache.argtypes=[]
    for idx,arm in enumerate(['H0735','frozen4','P0M','P1M','P0T','P1T','sLLFgrid','FULLintegrated']):
        ticks=[];days=0;issued=0
        for reg,p,j,k in selections:
            if r!=reg:continue
            z=list(f.policy_info('FULL' if arm=='FULLintegrated' else arm));mode,n,h,cad,rule,b,t,th,mu=z
            coeff=par[p,j] if arm=='FULLintegrated' else f.params[t][p,j];rule=31 if arm=='FULLintegrated' else rule
            lib.clear_cache();v,_=nt.run(f.days[p,j,k],np.ascontiguousarray(coeff,'d'),f.starts[p,j,k],mode,0,n,h,cad,mu,(p*8+j)*2+k+r*530739,rule,b,th)
            issued+=v[4];tmp=np.zeros(1024);n=lib.pop_latency(tmp,len(tmp));assert n<1024;ticks.extend(tmp[:n]);days+=1
        rows.append([r,arm,days,len(ticks),*np.quantile(ticks,[.5,.95,.99]),max(ticks),int(issued)])
 pd.DataFrame(rows,columns='regime arm panel_days replans p50_us p95_us p99_us max_us issued_violations'.split()).to_csv(O/'compiled_decision_latency.csv',index=False)
if __name__=='__main__':main()
