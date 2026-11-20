"""Pair the untouched published controllers and TwinResolve on the identical sampled case-day of each independent panel."""
import json,numpy as np,pandas as pd
import integrated as it, native as nt, fleet_batch as f
R,D,O=nt.R,nt.D,nt.O
def run():
 native=pd.read_csv(O/'native_independent.csv')
 selections=json.load(open(D/'native_independent_selection.json'));rows=[];measure=[]
 for r in (0,1):
    f.configure_data(3,r,'legacy');z=it.coeff(r);it.init(r);env=('normal','stress')[r]
    for reg,i,j,k in selections:
        if reg!=r:continue
        seed=(i*8+j)*2+k+r*530739
        for arm in ['H0735','frozen4','P0M','P1M','P0T','P1T','sLLFgrid','FULLintegrated']:
            if arm=='FULLintegrated':
                mode,n,h,cad,_,b,_,th,mu=f.policy_info('FULL');rule=31;pars=z['par'][i,j]
            else:
                mode,n,h,cad,rule,b,name,th,mu=f.policy_info(arm);pars=f.params[name][i,j]
            y,_=nt.run(f.days[i,j,k],np.ascontiguousarray(pars,'d'),f.starts[i,j,k],mode,0,n,h,cad,mu,seed,rule,b,th)
            assert y[4]==0;rows.append([env,i,j,k,arm,y[0],y[1],y[2]])
 for a in native.itertuples():
    _,env,arm=a.id.split('.');rows.append([env,a.panel,a.case,a.future_day,arm,a.unmet,a.cost,a.service])
 df=pd.DataFrame(rows,columns='env panel case future_day arm unmet cost service'.split());assert df.groupby(['env','panel']).size().eq(11).all()
 df.to_csv(O/'native_independent_paired_days.csv',index=False)
 for reg,ds in df.groupby('env'):
    u=ds.pivot(index='panel',columns='arm',values='unmet');c=ds.pivot(index='panel',columns='arm',values='cost');n=len(u);assert n==48
    rng=np.random.default_rng([443128,int(reg=='stress')]);step=rng.integers(n,size=(10000,n))
    for index in ('H0735','frozen4','sLLFgrid','P0M','ASAQC','ASAPM','sustainMPC'):
        d=(u[index]-u.FULLintegrated).to_numpy();dc=(c.FULLintegrated-c[index]).to_numpy()
        limits=np.quantile(d[step].mean(1),[.025,.975]);cp=np.quantile(dc[step].mean(1),[.025,.975])
        measure.append([reg,index,n,d.mean(),*limits,dc.mean(),*cp])
 pd.DataFrame(measure,columns='regime reference independent_panels gain_vs_reference lo hi extra_cost cost_lo cost_hi'.split()).to_csv(O/'native_independent_contrasts.csv',index=False)
if __name__=='__main__':run()
