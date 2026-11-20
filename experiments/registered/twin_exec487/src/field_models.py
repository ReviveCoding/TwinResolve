"""Train 16 factual predictors using chronological source weeks and evaluate external stations."""
from pathlib import Path
import os,sys,json,copy
import numpy as np,pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
R=Path(__file__).resolve().parents[1];D=R/'data';O=R/'results'
def prepare():
    f=np.load(D/'field_fresh.npz');d=dict(f);n=len(d['y'])
    # Online lookup for previous pilot, previous meter, and proposed pilot. Below 6 A is extrapolation.
    extra={k:[] for k in d}
    for p in range(0,33,8):
        for c in range(0,33,8):
            for new in range(0,33,8):
                st=[p,new,new-p,c,c,1.,c,p,5.,4.]
                row=['lookup','lookup','lookup',np.tile([p,c,0],(12,1)),st,[0.,0.,0.],np.tile([p,c,1.,float(p>0)],(12,1)),np.nan,[0.,0.,0.],'lookup']
                extra.get('current0',[]).append(float(c))
                for k,v in zip(('site','week','trace','seq','static','y','exposure','ah5','tail','role'),row):extra[k].append(v)
    return {k:np.concatenate([v,np.asarray(extra[k])]) for k,v in d.items()}
def main():
    data=prepare();role=data['role'];ns={'__name__':'external_field_module','__file__':str(R/'archive/src/neural.py'),'data_in':data}
    src=(R/'archive/src/neural.py').read_text().split('def main():')[0]
    src=src.replace("R=np.load(ROOT/'data'/'archive_steps.npz')","R=data_in")
    src=src.replace("R['period'],R['trace'],R['week']","R['role'],R['trace'],R['week']")
    src=src.replace("for p in sorted(set(period))","for p in ('train','dev','test')")
    src=src.replace('self.direction=kind.endswith(\'abc\')',"""self.direction=kind.endswith('abc')
  self.conv=kind.startswith('tcn')
  if self.conv:self.axis=2""")
    src=src.replace('self.enc=nn.LSTM(4,12,batch_first=True)',"""self.enc=(nn.Sequential(nn.Conv1d(4,12,3),nn.Tanh(),nn.Conv1d(12,12,3,dilation=2),nn.Tanh()) if self.conv else nn.LSTM(4,12,batch_first=True))""")
    src=src.replace('return self.enc(s)[1][0][-1]',"return self.enc(s.transpose(1,2))[:,:,-1] if self.conv else self.enc(s)[1][0][-1]")
    src=src.replace('h+=[self.encode(E[i])]','h+=[self.encode(W[i] if self.kind=="dual_wall" else E_SH[i] if self.kind=="dual_shuffle" else E[i])]')
    src=src.replace('if self.direction:\n   up',"""if self.kind=='tcn_monotone':
   step=nn.functional.softplus(out-2.).cumsum(1)
   sign=torch.sign(W[i,-1,0]*0+torch.as_tensor(rawx[i,2],dtype=torch.float32))
   return PREV[i]+sign[:,None]*step,None,None
  if self.direction:
   up""")
    src=src.replace('class Model(nn.Module):',"""E_SH=E.clone()
shuffle_rng=np.random.default_rng(21943)
for row in range(len(E_SH)):E_SH[row]=E[row,shuffle_rng.permutation(12)]
class Model(nn.Module):""")
    exec(src,ns)
    M=ns['models'];M['arx']=np.clip(Ridge(alpha=12.).fit(ns['flat'][ns['train']],ns['y'][ns['train']],sample_weight=ns['group_w'](ns['tin'])).predict(ns['flat']),0,80)
    # A censored filter infers cap intervals only from historical paired currents and observable pilots.
    x=data['static'];seq=data['seq'];recent=seq[:,:,1];cp=seq[:,:,0];truth=data['y'];P=ns['prior']
    caps=np.where(recent<cp-.8,recent,np.nan)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore');cap=np.nanmedian(caps,axis=1)
    cap=np.where(np.isfinite(cap),np.maximum(x[:,3],cap),np.maximum(x[:,1],x[:,3]))
    M['censored']=np.minimum(P,cap[:,None])
    arch={'persist':'persistence','physical':'physical','arx':'arx','tree':'trees','treeRes':'trees_residual','censored':'censored',
     'mlp':'mlp_direct','mlpRes':'mlp_resid','lstmWall':'lstm_direct','lstmDual':'dual_direct','lstmDualRes':'dual_resid','lstmDualABC':'dual_abc','lstmWallTwice':'dual_wall','lstmShuffled':'dual_shuffle','tcn':'tcn_direct','tcnMonotone':'tcn_monotone'}
    epochs={};sensitivity=[]
    for name,kind in list(arch.items())[6:]:
        seedset=(17,43,97,131,211);fits=[ns['fit'](kind,k) for k in seedset]
        M[kind]=np.mean([a for a,b in fits[:3]],axis=0);epochs[name]=[v for _,v in fits]
        for seed,(pred,ep) in zip(seedset,fits):
            for site,sub in [('source',role=='test'),('office',data['site']=='office_01'),('jpl',data['site']=='jpl')]:
                ids=np.flatnonzero(sub);err=np.abs(pred[ids]-ns['y'][ids]).mean(-1)
                if len(ids):sensitivity.append([name,seed,site,ep,np.average(err,weights=ns['group_w'](ids))])
        print(name,epochs[name],flush=True)
    pd.DataFrame(sensitivity,columns='model seed site epochs session_mae_A'.split()).to_csv(O/'field_seed_sensitivity.csv',index=False)
    arr=np.stack([M[arch[k]] for k in arch]);coef=ns['co']
    np.savez_compressed(D/'field_predictions.npz',names=list(arch),pred=arr,role=role)
    (O/'field_epochs.json').write_text(json.dumps(dict(epochs=epochs,physical=coef),indent=2))
    # Extrapolated 24-300 s uses common physical tail. Numerical voltage is an explicit 208 V scenario.
    lut=[];rows=[];bridge=[]
    for name,k in arch.items():
        p=M[k];prev=x[:,3]
        pts=np.c_[prev,p,P[:,2],P[:,2],P[:,2]];ah=np.trapezoid(pts,[0,4,12,24,60,120,300],axis=1)/3600
        if name in ('physical','lstmDualABC'):
            lut.append((ah[role=='lookup']*12).reshape(5,5,5))
        for env,mask in [('futureWeeks',role=='test'),('unseenSite',role=='external')]:
            if not mask.any():continue
            logs=pd.DataFrame(dict(week=data['week'][mask],trace=data['trace'][mask],err=np.abs(p[mask]-truth[mask]).mean(1)))
            ses=logs.groupby(['week','trace']).err.mean().reset_index();weeks=ses.week.unique();ci=ns['cis'](ses.err.to_numpy(),ses.week.to_numpy())
            mask5=mask&np.isfinite(data['ah5']);bridge_err=np.abs(ah[mask5]-data['ah5'][mask5])
            d={'id':f'F.{env}.{name}','n_events':mask.sum(),'n_sessions':len(ses),'n_weeks':len(weeks),'mae_A':ci[0],'lo':ci[1],'hi':ci[2],'mae4':np.abs(p[mask,0]-truth[mask,0]).mean(),'mae12':np.abs(p[mask,1]-truth[mask,1]).mean(),'mae24':np.abs(p[mask,2]-truth[mask,2]).mean(),'five_min_n':mask5.sum(),'five_min_Ah':bridge_err.mean() if len(bridge_err) else np.nan,'five_min_kWh_208V':.208*bridge_err.mean() if len(bridge_err) else np.nan}
            rows.append(d)
            for _,r in ses.iterrows():bridge.append([d['id'],r.week,r.trace,r.err])
    np.save(D/'current_lookup.npy',np.stack(lut));pd.DataFrame(rows).to_csv(O/'field.csv',index=False);pd.DataFrame(bridge,columns='id week trace mae_A'.split()).to_csv(O/'field_session.csv.gz',index=False)
if __name__=='__main__':
 with threadpool_limits(1):main()
