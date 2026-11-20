"""Joint departure/demand risk, reported-demand selection bounds, physics/thermal response and multichannel learning."""
import argparse,sys,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('sessions',type=Path);p.add_argument('context',type=Path);p.add_argument('out',type=Path);p.add_argument('stage',choices=['behavior','neural'])
a=p.parse_args();sys.path.insert(0,str(a.source/'src'));import observed
from common import grouped_effect,interval
def verify_public():
    manifests=json.loads((a.source/'inputs/session_public_manifest.json').read_text())
    for r in manifests:
        f=a.sessions/(r['site']+'_'+r['name'].replace(' ','_'));b=f.read_bytes()
        assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==r['sha']
    hashes=json.loads((a.source/'inputs/trace_public_hashes.json').read_text())
    for k,h in hashes.items():assert hashlib.sha256((a.source/'inputs/traces'/(k+'.gz')).read_bytes()).hexdigest()==h
    return len(manifests),len(hashes)
def behavior():
    ns,nt=verify_public();d=observed.sessions(a.sessions);reported=d.claimed&d['requested_energy (kWh)'].gt(0)
    t=d.cut.eq('tr')&reported; early=d.loc[t,'duration'].quantile(.25);high=d.loc[t,'requested_energy (kWh)'].quantile(.75)
    d['early']=d.duration<=early;d['high']=d['requested_energy (kWh)']>=high;d['joint']=d.early&d.high
    d['cell']=(d.hour//3).astype(int)*2+(d.dow>=5)
    train=d[t];data=[];scores=[]
    for site in ['caltech','jpl']:
        raw=d[d.cut.eq('test')&d.site.eq(site)];r=raw[reported.loc[raw.index]];y=r.joint.to_numpy(float)
        prior=train[['early','high','joint']].mean().to_numpy();pred=[]
        for cell in r.cell:
            part=train[train.cell==cell];post=(part[['early','high','joint']].sum().to_numpy()+24*prior)/(len(part)+24);pred.append(post)
        p=np.asarray(pred);pq=p[:,0]*p[:,1];pj=p[:,2]
        for name,pr in [('independent',pq),('joint',pj),('pooled_joint',np.full(len(y),prior[2]))]:
            er=(pr-y)**2;loss=-(y*np.log(np.clip(pr,1e-6,1))+(1-y)*np.log(np.clip(1-pr,1e-6,1)))
            scores.append((site,name,len(r),len(raw),y.mean(),pr.mean(),er.mean(),loss.mean(),*grouped_effect((pq-y)**2-er,r.week)))
        # Bounds on the joint population rate: only unreported AND observed-early sessions may also be high demand.
        unreported=raw.loc[~reported.loc[raw.index]];lb=r.joint.sum()/len(raw);ub=(r.joint.sum()+unreported.early.sum())/len(raw)
        data.append((site,len(raw),len(r),len(unreported),int(unreported.early.sum()),lb,ub))
    pd.DataFrame(scores,columns='site model scored all_sessions event_rate mean_prediction brier logloss gain_vs_independent lo hi'.split()).to_csv(a.out/'observed_joint_tail.csv',index=False)
    pd.DataFrame(data,columns='site all_sessions reported missing missing_early population_min population_max'.split()).to_csv(a.out/'missing_demand_bounds.csv',index=False)
    (a.out/'observed_thresholds.json').write_text(json.dumps(dict(training_reporters=len(train),early_minutes=early,high_kWh=high,verified_session_archives=ns,verified_traces=nt)))
def neural():
    import torch
    from torch import nn
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    d=observed.currents(return_windows=True).copy();ix=pd.read_json(a.source/'inputs/trace_sampling.json')
    starts={}
    for g in d.trace.unique():
        r=pd.read_csv(a.source/'inputs/traces'/(g+'.gz'),usecols=[0]);starts[g]=pd.to_datetime(r.iloc[:,0],utc=True,format='mixed').min()
    end=pd.to_datetime(d.trace.map(starts),utc=True)+pd.to_timedelta(d.elapsed,unit='min')
    ctx=pd.read_csv(a.context,index_col=0,parse_dates=True).sort_index();cols=['temp','demand','gen','price'];ctx=ctx[cols]
    # Fixed 48-hour lag for archival channels. Event times available, original issuing/revision times are not.
    x=d[[f'i{i}' for i in range(6)]].to_numpy(dtype='float32')[:,:,None]/32.; yy=d.h1.to_numpy(dtype='float32')/32.
    hourly=np.stack([ctx.reindex(pd.DatetimeIndex(end-pd.Timedelta(hours=48,minutes=5*(5-j))).floor('h')).to_numpy(float) for j in range(6)],axis=1)
    train=(d.site.eq('caltech') & d.period.eq('2019-05-01')).to_numpy()
    scale=np.nanstd(hourly[train],axis=(0,1));center=np.nanmean(hourly[train],axis=(0,1));assert np.isfinite(center).all()
    mask=np.isfinite(hourly);hh=np.where(mask,(hourly-center)/np.maximum(scale,1e-6),0).clip(-6,6).astype('float32')
    tr=np.flatnonzero(train);te=np.flatnonzero(d.period.eq('2020-02-01').to_numpy());assert set(d.trace[tr]).isdisjoint(d.trace[te])
    n=len(d);allpred={};w=[0,1,2,3]
    for kind,cs in [('charge',[]),('weather',[0]),('grid',[1,2,3]),('all',w),('shuffled_context',w)]:
        raw=np.zeros((n,6,9),dtype='float32');raw[:,:,:1]=x
        if cs:
            used=hh.copy();m=mask.copy()
            if kind=='shuffled_context':
                rnd=np.random.default_rng(3881)
                for _,gg in d.groupby(['site','period']):
                    ind=gg.index.to_numpy();sh=rnd.permutation(ind);used[ind]=hh[sh];m[ind]=mask[sh]
            for c in cs:raw[:,:,1+c]=used[:,:,c];raw[:,:,5+c]=m[:,:,c]
        x0=torch.tensor(raw);y0=torch.tensor(yy)
        for method in ['supervised','next','mask','both']:
            if kind not in ('charge','all') and method!='next':continue
            key=(kind,method);outs=[]
            for seed in [17,43,97]:
                torch.manual_seed(seed);rng=np.random.default_rng(seed)
                class Net(nn.Module):
                    def __init__(self):
                        super().__init__();self.emb=nn.Linear(10,24);self.pos=nn.Parameter(torch.zeros(1,6,24));self.att=nn.TransformerEncoderLayer(24,3,48,dropout=0,batch_first=True);self.head=nn.Linear(24,1)
                    def forward(self,x):return self.head(self.att(self.emb(x)+self.pos)).squeeze(-1)
                net=Net();opt=torch.optim.AdamW(net.parameters(),lr=.001)
                for it in range(320):
                    idx=rng.choice(tr,96);xx=torch.cat([x0[idx],torch.zeros(len(idx),6,1)],dim=2);warm=it<160 and method!='supervised'
                    if warm and method in ('mask','both'):
                        loc=rng.integers(0,5,len(idx));ix0=np.arange(len(idx));pres=xx[ix0,loc,0].clone();xx[ix0,loc,0]=0;xx[ix0,loc,-1]=1
                    if warm and method in ('next','both'):
                        # Predict the final *observed prefix* value from its first five, never expose target token.
                        xp=torch.cat([x0[idx],torch.zeros(len(idx),6,1)],dim=2);last=xp[:,-1,0].clone();xp[:,-1,0]=0;xp[:,-1,-1]=1
                        nl=nn.functional.l1_loss(net(xp)[:,-1],last)
                    if not warm:loss=nn.functional.l1_loss(net(xx)[:,-1],y0[idx])
                    elif method=='next':loss=nl
                    else:
                        ml=nn.functional.l1_loss(net(xx)[ix0,loc],pres);loss=ml if method=='mask' else .5*(ml+nl)
                    opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
                net.eval()
                with torch.no_grad():
                    preds=np.concatenate([net(torch.cat([x0[z],torch.zeros(len(z),6,1)],2))[:,-1].numpy() for z in np.array_split(te,16)])*32
                    outs.append(np.maximum(0,preds))
            allpred[key]=np.stack(outs);print('completed',kind,method,flush=True)
    y=yy[te]*32;ref=abs(allpred['charge','supervised']-y).mean(0);rows=[];co=[]
    for name,zz in allpred.items():
        for site in ['caltech','jpl']:
            masksite=d.site.to_numpy()[te]==site;e=abs(zz[:,masksite]-y[masksite]);base=abs(allpred['charge','next'][:,masksite]-y[masksite])
            rows.append((*name,site,int(masksite.sum()),d.trace.iloc[te[masksite]].nunique(),e.mean(),(e>2).mean(),*grouped_effect(ref[masksite]-e.mean(0),d.trace.iloc[te[masksite]]),*grouped_effect((base-e).mean(0),d.trace.iloc[te[masksite]])))
            co.append((site,int(masksite.sum()),*mask[te[masksite],-1].mean(axis=0)))
    pd.DataFrame(rows,columns='context objective site windows sessions current_MAE tail_gt2A gain_vs_supervised lo hi gain_vs_charge_next next_lo next_hi'.split()).to_csv(a.out/'context_pretraining.csv',index=False)
    pd.DataFrame(co,columns='site windows weather demand generation price'.split()).drop_duplicates().to_csv(a.out/'context_availability.csv',index=False)
    (a.out/'context_protocol.json').write_text(json.dumps(dict(nonpadding_input_tokens=320*96*6,updates=320,seeds=[17,43,97],channels=cols,lag_hours=48,utc=True,original_as_of_vintages=False,pretrain_does_not_see_evaluation=True)))
with threadpool_limits(limits=1):
    if a.stage=='behavior':behavior()
    else:neural()
