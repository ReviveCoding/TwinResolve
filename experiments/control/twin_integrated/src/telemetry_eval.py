from run_config import *
from accept import *
from collections import defaultdict
def windows(path):
    f=pd.read_csv(path,compression='gzip')
    p='Actual Pilot (A)';a='Charging Current (A)'
    if p not in f or a not in f:return [],[],[]
    f['t']=pd.to_datetime(f.iloc[:,0],format='mixed',utc=True,errors='coerce')
    f=f.dropna(subset=['t',p,a]);f=f[f[p].between(0,80)&f[a].between(0,80)].set_index('t').sort_index()
    if not len(f):return [],[],[]
    r=f[[p,a]].resample('5min').last();v=r.to_numpy();xs=[];npil=[];actual=[]
    for j in range(6,len(v),2):
        if not np.isfinite(v[j]).all() or v[j,0]<4:continue
        h=v[j-6:j];m=np.isfinite(h).all(1)
        if m.sum()<3:continue
        clean=np.nan_to_num(h);xs.append(np.column_stack([clean[:,0],clean[:,1],m,np.ones(6)]))
        npil.append(v[j,0]);actual.append(v[j,1])
    return xs,npil,actual
def main():
    from bankrun import k
    prior=k.ROOT/'inputs/prior/inputs';manifest=json.loads((prior/'trace_sampling.json').read_text())
    jobs=[(x['site']+'_'+x['period'][:4],x['digest'],prior/'traces'/(x['digest']+'.gz')) for x in manifest]
    jobs.extend([('office_new',p.stem,p) for p in (DATA/'office').glob('*.gz')]);packs=defaultdict(list);coverage=[]
    for site,ident,path in jobs:
        x,p,y=windows(path) if path.is_file() else ([],[],[]);coverage.append([site,ident,len(x)])
        if len(x):packs[site].append((np.asarray(x,'f'),np.asarray(p,'f'),np.asarray(y,'f'),np.repeat(ident,len(x))))
    pd.DataFrame(coverage,columns=['site_period','trace','eligible_windows']).to_csv(OUT/'telemetry_coverage.csv',index=False)
    rows=[];b=pickle.loads((W/'boost.pkl').read_bytes())
    onames=['em','hmm','filter','vanilla','gru_d','tcn','boost','persistence','filter_without_clock']
    for site,pack in packs.items():
        x,p,y,ids=(np.concatenate([g[i] for g in pack]) for i in range(4))
        final=np.minimum(LEVEL,p[:,None]);ob=emission(torch.tensor(p),torch.tensor(y)).numpy()
        for name in onames:
            if name=='persistence':
                ix=np.maximum(0,5-np.argmax(x[:,::-1,2],axis=1));pred=np.minimum(p,x[np.arange(len(x)),ix,1]);nl=np.full(len(x),np.nan)
            else:
                if name=='boost':pr=b.predict_proba(boost_features(x))
                elif name in ('em','hmm'):pr=infer(restore(name,1,0,17,name),x)
                else:
                    def acc(seed):
                        if name.startswith('filter'):return restore('filter',1,int(name=='filter'),seed)
                        return restore(name,0 if name=='vanilla' else 1,0 if name=='vanilla' else 1,seed,
                                       f'{name}_{0 if name=="vanilla" else 1}_{0 if name=="vanilla" else 1}_{seed}')
                    pr=np.mean([infer(acc(seed),x) for seed in CFG['model_seeds']],axis=0)
                pred=(pr*final).sum(-1);nl=-np.log(np.maximum(1e-10,(pr*ob).sum(-1)))
            for key in np.unique(ids):
                m=ids==key;rows.append([site,key,name,int(m.sum()),np.mean(abs(pred[m]-y[m])),np.nan if name=='persistence' else nl[m].mean()])
    pd.DataFrame(rows,columns=['site_period','trace','method','windows','mae_next_measured_A','observation_nll']).to_csv(OUT/'telemetry_models.csv',index=False)
    print('measured windows',sum(x[-1] for x in coverage),flush=True)
if __name__=='__main__':main()
