from pathlib import Path
import runpy,sys,numpy as np,pandas as pd
import native as nt
R,D,O=nt.R,nt.D,nt.O
def main():
 d=pd.read_csv(O/'native_episodes.csv');p=runpy.run_path(str(R/'src/public_cert.py'));z=pd.read_csv(next(D.glob('moer_*SCE*')));p['init'].__globals__['MO']=np.ascontiguousarray(z[[f'f{i}' for i in range(1,13)]].to_numpy())
 records=[]
 for r in (0,1):
    day=np.load(D/f'cohort_3_{r}.npz')['day'][0];p['init'](r);par=np.array([0,0,0,0,float(r)])
    for j in range(8):
      for k in (0,1):
        for m,name in ((30,'ASAQC'),(31,'sustainMPC')):
            val,_=nt.run(day[j,k],par,108,m,0,0,72,1,1.,2*j+k,0,0,0.)
            id=f'B.{("normal","stress")[r]}.{name}';raw=d[(d.id==id)&(d.case==j)&(d.future_day==k)].iloc[0]
            records.append([id,j,k,raw.unmet,val[0],val[0]-raw.unmet,raw.cost,val[1],raw.violations,val[4]])
 pd.DataFrame(records,columns='id case future_day native_U port_U port_minus_native_U native_cost port_cost native_violations port_violations'.split()).to_csv(O/'public_shadow.csv',index=False)
if __name__=='__main__':main()
