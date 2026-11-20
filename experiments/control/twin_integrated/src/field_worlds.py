from run_config import *
import pandas as pd
import kernel as k
from people_data import nrel,hashnum
import site_replay as site
def build_boulder():
    d=pd.read_csv(DATA/'boulder.csv.gz')
    for src,dst in [('Start_Date___Time','start_date_time'),('End_Date___Time','end_date_time')]:
        d[dst]=pd.to_datetime(d[src],format='mixed',errors='coerce')
    d['energy_charged']=pd.to_numeric(d.Energy__kWh_,errors='coerce')
    d['station']=d.Station_Name;d['dwell']=(d.end_date_time-d.start_date_time).dt.total_seconds()/60
    d=d[d.dwell.between(2,1440)&d.energy_charged.between(.1,150)].copy()
    d['date']=d.start_date_time.dt.date.astype(str);d['group']=d.start_date_time.dt.to_period('W').astype(str)
    # This source has neither requested energy nor a declared deadline. Estimate forecasts from earlier completed sessions.
    d['cut']=np.where(d.start_date_time.dt.year==2023,'test','history');return d
def make(which):
    boulder=which in ('boulder','boulder_clean')
    sources=[('Boulder',build_boulder())] if boulder else [('NREL',nrel()),*site.acn_sessions().groupby('site')]
    physical=site.lag_table();fleets=[];theta=[];dows=[];met=[];counts=[];keys=[]
    for s,d in sources:
        if which=='boulder_clean':
            unique_fields=['station','start_date_time','end_date_time','energy_charged']
            before=d.groupby('cut').size()
            d=d.drop_duplicates(unique_fields).copy()
            after=d.groupby('cut').size()
            save_json(OUT/'verified_boulder_input_counts.json',
                      {k:{'eligible_rows':int(before[k]),'distinct_rows':int(after[k])} for k in after.index})
        d=d[(d.energy_charged>0)&d.end_date_time.notna()].copy()
        d['date']=d.start_date_time.dt.date.astype(str)
        # The Boulder archive contains multiple public stations across town; build separate parking-location days.
        groupcols=['date','station'] if boulder else ['date']
        grouped=d[d.cut=='test'].groupby(groupcols)
        pool={k:g.sort_values('end_date_time') for k,g in d[d.start_date_time>=pd.Timestamp('2022-01-01')].groupby('station')} if boulder else {'':d.sort_values('end_date_time')}
        for key,gg in grouped:
            day=key[0] if isinstance(key,tuple) else key
            station=key[1] if boulder else ''
            if len(gg)<2:continue
            past=pool[station];stop=past.end_date_time.searchsorted(gg.start_date_time.min());calc=past.iloc[max(0,stop-56):stop]
            if boulder and len(calc)<12:continue
            if len(calc)<6:continue
            g=gg.sort_values(['start_date_time','station'])
            if len(g)>8:g=g.iloc[np.sort(np.random.default_rng(hashnum('NREL-day|'+day)).choice(len(g),8,replace=False))]
            n=len(g);mid=pd.Timestamp(day);ar=np.floor((g.start_date_time-mid).dt.total_seconds()/300).to_numpy()
            dep=np.maximum(ar+1,np.ceil((g.end_date_time-mid).dt.total_seconds()/300).to_numpy())
            if boulder:
                estdur=np.full(n,calc.dwell.median()/5);estreq=np.full(n,calc.energy_charged.median());th=np.zeros(5)
            else:
                prev=calc.iloc[np.random.default_rng(hashnum('NREL-support|'+day)).permutation(len(calc))[:6]]
                lt=np.log(prev.dwell/prev.reported);le=np.log(np.maximum(.1,prev.energy_charged)/prev.kwh_requested).clip(-1.2,.8)
                th=np.array([.517*(.55*np.median(lt)+.45*np.quantile(lt,.2)),.517*(.55*np.median(le)+.45*np.quantile(le,.8)),0,0,0.])
                estdur=g.reported.to_numpy()/5;estreq=g.kwh_requested.to_numpy()
            ph=np.array([hashnum('phase|'+str(a))%3 for a in g.station])
            la=site.draw_lags(s+day,g.station,physical)
            mix=np.random.default_rng(hashnum('integrated-mix|'+s+day+str(station))).choice(3,p=[.6198332248075243,.20568630160728132,.17448047358519436])
            for target,need in ([('delivered',g.energy_charged.to_numpy())] if boulder else [('requested',estreq),('delivered',g.energy_charged.to_numpy())]):
                for name in ['instant','sampled_capped','ten_min']:
                    rw=np.column_stack([ar,dep,estdur,need,estreq,np.full(n,32),np.full(n,28),np.full(n,.8),la[name],np.full(n,.4),ph])
                    arr=np.zeros((8,11));arr[:n]=rw;fleets.append(arr);counts.append(n);dows.append(mid.weekday());theta.append(np.tile(th,(9,1)))
                    met.append([0,0,0,0,mix,0,0,0,0,0]);keys.append([s,day,str(mid.to_period('W')),station,n,target,name])
    np.savez_compressed(DATA/(which+'_worlds.npz'),fleets=fleets,n=counts,theta=theta,dow=dows,meta=met)
    pd.DataFrame(keys,columns=['site','day','week','station','n','target','lag']).to_csv(DATA/(which+'_keys.csv'),index=False)
    print(which,len(fleets),flush=True)
if __name__=='__main__':make(sys.argv[1])
