"""Real multichannel arrival forecasting. All histories end before the next-hour outcome."""
from pathlib import Path
import os,sys,json
import numpy as np,pandas as pd,torch
from torch import nn
from setup_kernel import ROOT
from observations import ratio_ci
R=ROOT/'cache'
def arrays():
    ee=pd.concat([pd.read_csv(p) for p in R.glob('eia_*.csv')],ignore_index=True);ee.index=pd.to_datetime(ee['UTC Time at End of Hour'],format='mixed',utc=True);ee=ee[~ee.index.duplicated()].sort_index()
    ee=ee[['Demand (MW)','Net Generation (MW) from Solar','Net Generation (MW) from Wind']].apply(lambda v:pd.to_numeric(v.astype(str).str.replace(',',''),errors='coerce'))
    ww=pd.concat([pd.read_csv(p) for p in R.glob('noaa_*.csv')],ignore_index=True).set_index('DATE')
    ww=ww[['TEMP','WDSP','PRCP']].apply(pd.to_numeric,errors='coerce');ww=ww.mask((ww.abs()>999)|(ww.PRCP>90).to_numpy()[:,None].repeat(3,axis=1))
    feats=[];targets=[];meta=[]
    for p in sorted(Path(os.environ['ACN_SESSIONS']).glob('*.csv.gz')):
        site,start,end=p.name.replace('.csv.gz','').split('_');a=pd.read_csv(p)
        arr=pd.to_datetime(a.arrival,utc=True,format='mixed');dep=pd.to_datetime(a.departure,utc=True,format='mixed')
        ix=pd.date_range(pd.Timestamp(start,tz='America/Los_Angeles'),pd.Timestamp(end,tz='America/Los_Angeles')+pd.Timedelta(days=1),freq='h',inclusive='left').tz_convert('UTC')
        counts=arr.dt.floor('h').value_counts().reindex(ix,fill_value=0).to_numpy();completed=pd.Series(a['delivered_energy (kWh)'].to_numpy(),index=dep.dt.floor('h')).groupby(level=0).sum().reindex(ix,fill_value=0).to_numpy()
        local=ix.tz_convert('America/Los_Angeles');h=local.hour;dow=local.weekday
        ex=ee.reindex(ix-pd.Timedelta(hours=48)).to_numpy();wt=ww.reindex((local-pd.Timedelta(days=2)).strftime('%Y-%m-%d')).to_numpy()
        tariff=np.where((h>=16)&(h<21),.36,np.where((h>=10)&(h<15),.09,.18))
        x=np.column_stack([counts,completed,np.sin(h*np.pi/12),np.cos(h*np.pi/12),dow>=5,ex,wt,tariff]);js=np.arange(12,len(ix))
        feats.append(x[js[:,None]+np.arange(-12,0)]);targets.append(counts[js]);cut={'2019-05-01':'fit','2019-09-01':'dev','2020-02-01':'cal','2021-05-01':'test'}[start]
        meta.extend((site,cut,s.strftime('%Y-%m-%d')) for s in local[js])
    x=np.concatenate(feats);y=np.concatenate(targets);m=pd.DataFrame(meta,columns=['site','cut','day'])
    train=(m.site.eq('caltech')&m.cut.eq('fit')).to_numpy();v=x[train].reshape(-1,x.shape[-1]);med=np.nanmedian(v,axis=0);med[~np.isfinite(med)]=0
    missing=np.mean(~np.isfinite(x),axis=(0,1));x=np.where(np.isfinite(x),x,med);mu=x[train].mean(axis=(0,1));sd=np.maximum(.1,x[train].std(axis=(0,1)))
    xx=np.clip((x-mu)/sd,-7,7)
    np.savez_compressed(ROOT/'inputs/context_windows.npz',x=xx.astype('f'),y=y,site=m.site.to_numpy(str),cut=m.cut.to_numpy(str),day=m.day.to_numpy(str))
    (ROOT/'results/context_coverage.json').write_text(json.dumps(dict(missing_by_channel=missing.tolist(),medians=med.tolist(),time='grid reports lagged 48 h, weather 2 d; later archive revisions cannot be reconstructed',tariff='published project design schedule; not a measured ISO price'),indent=2))
    return xx,y,m
class Model(nn.Module):
    def __init__(self,d):
        super().__init__();self.e=nn.Linear(d,16);self.pos=nn.Parameter(torch.randn(1,12,16)*.02);self.enc=nn.TransformerEncoderLayer(16,2,32,dropout=0,batch_first=True)
        self.task=nn.Linear(16,1);self.pre=nn.Linear(16,d)
    def hid(self,x):return self.enc(self.e(x)+self.pos)
def run():
    torch.set_num_threads(1)
    if '--from-windows' in sys.argv:
        with np.load(ROOT/'inputs/context_windows.npz') as z:
            x,y=z['x'].astype(float),z['y'];m=pd.DataFrame({k:z[k] for k in ('site','cut','day')})
    else:x,y,m=arrays()
    tr=np.flatnonzero((m.site=='caltech')&(m.cut=='fit'));test=np.flatnonzero(m.cut=='test')
    arm={'charging_clock':[0,1,2,3,4],'all':list(range(12)),'no_weather':[0,1,2,3,4,5,6,7,11],'no_load':[0,1,2,3,4,6,7,8,9,10,11],'no_renewables':[0,1,2,3,4,5,8,9,10,11],'no_tariff':list(range(11))}
    runs=[];Y=torch.tensor(np.log1p(y),dtype=torch.float32);err={}
    for key,ids in arm.items():
        X=torch.tensor(x[:,:,ids],dtype=torch.float32)
        for mode in (['direct','more_supervision','masked','next','both'] if key in ['all','charging_clock'] else ['both']):
            for seed in [17,43,97]:
                torch.manual_seed(seed);rng=np.random.default_rng(seed);pre=np.random.default_rng(77+seed);mo=Model(len(ids));opt=torch.optim.AdamW(mo.parameters(),lr=.002)
                prep=48 if mode in ['masked','next','both'] else 0;sup=96 if mode=='more_supervision' else 48
                for epoch in range(prep+sup):
                    warm=epoch<prep;i=(pre if warm else rng).choice(tr,48);tmp=X[i].clone()
                    if warm:
                        pos=pre.integers(1,11,48);original=tmp[np.arange(48),pos].clone()
                        if mode in ['masked','both']:tmp[np.arange(48),pos]=0
                        target_next=tmp[:,-1].clone();tmp[:,-1]=0
                        pred=mo.pre(mo.hid(tmp));L=(pred[np.arange(48),pos]-original).square().mean()
                        Ln=(pred[:,-1]-target_next).square().mean();L=Ln if mode=='next' else (L+Ln)*.5 if mode=='both' else L
                    else:L=(mo.task(mo.hid(tmp)[:,-1]).ravel()-Y[i]).square().mean()
                    opt.zero_grad();L.backward();opt.step()
                with torch.inference_mode():p=np.concatenate([mo.task(mo.hid(X[ii])[:,-1]).ravel().numpy() for ii in np.array_split(test,32)])
                vals=np.maximum(0,np.expm1(np.clip(p,-1,4)));err.setdefault((key,mode),[]).append(abs(vals-y[test]))
                for site in ['caltech','jpl']:
                    ok=m.iloc[test].site.eq(site).to_numpy();e=vals[ok]-y[test][ok];runs.append([site,key,mode,seed,prep,sup,ok.sum(),np.mean(abs(e)),np.sqrt(np.mean(e**2))])
    # Strong, fit-only hour-of-week comparator, reconstructed from the last completed hour of each sequence.
    group=np.round(x[:, -1,2:5],4);_,codes=np.unique(group,axis=0,return_inverse=True);profile={k:np.median(y[tr][codes[tr]==k]) for k in np.unique(codes[tr])};base=abs(np.array([profile.get(c,np.median(y[tr])) for c in codes[test]])-y[test])
    contrasts=[]
    for key,arr in err.items():
        e=np.mean(arr,0)
        for bn,b in [('hour_week_profile',base),('charging_only_both',np.mean(err['charging_clock','both'],0)),('all_more_supervision',np.mean(err['all','more_supervision'],0))]:
            for site in ['caltech','jpl']:
                ok=m.iloc[test].site.eq(site).to_numpy();contrasts.append([site,*key,bn,*ratio_ci((b-e)[ok],m.iloc[test].day.to_numpy()[ok])])
    pd.DataFrame(runs,columns='site channels training seed pre_steps supervised_steps hours MAE RMSE'.split()).to_csv(ROOT/'results/context_arrivals.csv',index=False)
    pd.DataFrame(contrasts,columns='site channels training baseline MAE_gain lo hi'.split()).to_csv(ROOT/'results/context_contrasts.csv',index=False)
if __name__=='__main__':run()
