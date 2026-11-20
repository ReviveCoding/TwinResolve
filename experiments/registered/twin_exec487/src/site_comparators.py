"""Recompute dated site replays using published QC priorities and archived tariff window coefficients."""
from pathlib import Path
import ctypes as ct,sys,os,subprocess
import numpy as np,pandas as pd
import site_replay as site,native as nt
R,D,O=nt.R,nt.D,nt.O
def main():
 text=(R/'src/site_replay.py').read_text();start=text.index('def build():');end=text.index('def phmap():');code=text[start:end]
 code=code.replace("'src/dispatch.cpp'","'src/public_cert.cpp'").replace("'src/site.cpp'","'src/site_public.cpp'").replace("'src/site.tmp.so'","'src/site_public.tmp.so'").replace("'src/site.so'","'src/site_public.so'")
 hook="s=s.replace('t>=512'"
 more="""s=s.replace('if(mode==0)left=max(3,left);','''if(mode==29){
        double intensity=r[4]/std::max(.01,r[2]*r[5]*.208/12);
        double ratio=price(t)==9?.40:(price(t)==18?.94:1.35);
        if(intensity>=.55)left=std::max(3,int(std::round(r[2]*std::exp(u[0])*ratio))-(t-int(r[0])));
      }if(mode==0||mode==29)left=max(3,left);''')
    s=s.replace('if(mode>=6){','if(mode>=6&&mode<=8){')
    """
 code=code.replace(hook,more+hook);ns=dict(vars(site));exec(code,ns);ns['build']()
 q=ct.CDLL(str(R/'src/site_public.so'));i=ct.c_int;p=nt.fp;q.configure.argtypes=[i,i,i,i,i,ct.c_double,ct.c_ulonglong,i];q.replay_sensitivity.argtypes=[p,i,p,i,p,i,i,i,ct.c_double,nt.ip,i];q.set_reports.argtypes=[p,i];q.get_site.argtypes=[p,i];q.load_tables.argtypes=[p]*5;nt.load=q.load_tables;nt.tables(0)
 result=[]
 for name in ('Caltech','JPL'):
    day,rep,tg,dates,_,fac,_=site.design(name);n=len(day)
    for law,dyn in [('legacy',0),('live4',1),('live14',2)]:
        for arm,mode in [('ASAQC',30),('tariff6h',29)]:
            q.configure(mode,0,0,72,1 if mode==30 else 3,1.,123,-1);q.set_reports(rep,n);v=np.empty(6+n);logs=np.zeros(6,'i');pa=np.array([0,0,0,0,0.]);q.replay_sensitivity(day,n,pa,1,v,108,0,0,0.,logs,dyn);assert v[4]==0
            vals=np.empty((n,4));q.get_site(vals,n)
            for d in np.unique(dates):
                for k,target in enumerate(('declared_timestamped','delivered_proxy')):
                    mask=(d==dates)&np.isfinite(tg[:,k])
                    if not mask.any():continue
                    gap=np.maximum(0,tg[mask,k]-vals[mask,0]);result.append([f'T.{name}_{law}.{arm}',d,target,int(mask.sum()),gap.mean(),vals[mask,1].mean(),(gap<=.5).mean(),vals[mask,0].sum(),v[4]])
            print(name,law,arm,flush=True)
 old=pd.read_csv(O/'site_days.csv.gz');new=pd.DataFrame(result,columns=old.columns)
 old=old[~old.id.isin(new.id)];pd.concat([old,new],ignore_index=True).to_csv(O/'site_days.csv.gz',index=False)
if __name__=='__main__':main()
