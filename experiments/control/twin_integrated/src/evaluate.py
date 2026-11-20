from run_config import *
from actions import *
import hashlib
from collections import defaultdict
from trees import CONTROL
PRED=ROOT/'build/predictions';PRED.mkdir(exist_ok=True)
def models():
    return sorted(W.glob('*.head'))
def parse_name(path):
    variant,bits,seed=path.stem.rsplit('_',2)
    return variant,*map(int,bits),int(seed)
def predict_split(split,subset='all'):
    z,s,delta,lab,cuts,b,who,sign,steps=dataset(split)
    all_models=models()
    if subset=='main':all_models=[p for p in all_models if p.stem.startswith('main_1111_')]
    if subset=='factor':all_models=[p for p in all_models if p.stem.startswith('main_')]
    inputs=None;prev=None;ready=[];groups=defaultdict(list)
    for path in all_models:
        variant,c,t,g,d,seed=parse_name(path)
        obskey=variant if variant in ('em','hmm','tcn','gru_d') else 'filter'
        groups[obskey,c,t,seed].append((path,variant,g,d))
    for (obskey,c,t,seed),lst in groups.items():
        inputs=None
        for path,variant,g,d in lst:
            ident=path.stem
            dest=PRED/(split+'__'+ident+'.npz')
            if dest.exists():continue
            if inputs is None:
                obs=observer_for(c,t,seed,obskey);inputs=inputs_for(s,delta,b,who,sign,obs,t)
            model=Head(g,d,variant);model.load_state_dict(torch.load(path,weights_only=True));model.eval()
            scores,r,a,gg=predict(model,inputs)
            np.savez_compressed(dest,score=scores.astype('f'),r=r.astype('f'),a=a.astype('f'),g=gg.astype('f'))
    print('predicted',split,len(all_models),flush=True)
def cert(s,delta,lab,cuts,b,r,a):
    B=len(s);masks=np.array([1<<k for k in range(8)])
    lo=np.zeros((B,4));proposal=(a>=.50)&(s[:,:,0]>0);required=(r>=.50)&proposal
    for cut in [proposal,required]:
        idx=(cut@masks).astype(int);base=cuts[np.arange(B),idx]
        diff=np.maximum(0,b[:,None,:]-delta)-b[:,None,:]
        lo=np.maximum(lo,base[:,None]+(diff*cut[:,None,:]).sum(-1))
    exact=lab[:,17:21];upper=lab[:,21:25];hb=lab[:,[0]]
    assert np.all(lo<=exact) and np.all(exact<=upper)
    unclear=(lo<=hb)&(upper>hb)
    valid=(lo<=hb)&((upper<=hb)|(unclear&(exact<=hb)))
    floor=((delta<0)&((s[:,:,7][:,None,:]<-.10)|(s[:,:,8][:,None,:]<-.10))).any(-1)
    valid &= ~floor;valid[:,0]=True
    return valid,unclear,lo,upper
def choose(scores,valid,threshold):
    v=scores.copy();v[~valid]=-1e12;v[:,1:]-=threshold
    return v.argmax(axis=1).reshape(-1,5)
def rollout(z,choice):
    ii=np.arange(len(choice));first=choice[:,0];second=choice[ii,1+first];return z['leaf'][ii,first,second],first,second
def loadpred(split,name):
    prefix=split+'__'+name
    if name.endswith('_avg'):
        prefix=prefix[:-3];files=[PRED/(prefix+str(s)+'.npz') for s in CFG['model_seeds']]
    else:files=[PRED/(prefix+'.npz')]
    rows=[dict(np.load(p)) for p in files];return {k:np.mean([q[k] for q in rows],axis=0) for k in rows[0]}
def operate(split,name,threshold,policy='learn',trace=False):
    z,s,d,lab,cuts,b,who,sign,steps=dataset(split)
    q=loadpred(split,name);v,unclear,lo,up=cert(s,d,lab,cuts,b,q['r'],q['a'])
    sc=q['score'].copy()
    if policy=='exact_joint':sc=lab[:,[0]]-lab[:,17:21]
    elif policy=='frozen_exact':sc=lab[:,29:33]
    elif policy=='always_keep':sc*=0
    elif policy=='arbitrary_cut':
        j=cuts.argmax(-1);m=MASKS[j];sc=(d*m[:,None]).sum(-1).astype('f')
    elif policy=='single_risk':sc=(d*((q['a']+q['r'])/2)[:,None]).sum(-1)
    elif policy=='only_graph':sc=q['g']
    elif policy=='uncertified':v[:]=True
    elif policy=='lower_only':v=lo<=lab[:,[0]]
    elif policy=='upper_only':v=up<=lab[:,[0]];v[:,0]=True
    elif policy=='always_exact':v=(lab[:,17:21]<=lab[:,[0]])&~((d<0)&((s[:,:,7][:,None]<-.1)|(s[:,:,8][:,None]<-.1))).any(-1);v[:,0]=True
    elif policy=='oracle':
        leaf=z['leaf'];n=z['n'];base=z['controls'][:,0,4:];loss=np.maximum(0,base[:,None,None]-leaf[:,:,:,4:]).max(-1)
        u=-leaf[:,:,:,0]-1.5*leaf[:,:,:,1]-.22*loss;flat=u.reshape(len(n),-1).argmax(-1)
        return leaf[np.arange(len(n)),flat//4,flat%4],(flat//4,flat%4),{}
    opt=choose(sc,v,threshold);out,first,second=rollout(z,opt)
    paths=np.stack([np.zeros(len(first),int),1+first],axis=1)+5*np.arange(len(first))[:,None];acts=np.c_[first,second]
    rows=paths.ravel();selected=acts.ravel();active=s[rows,:,0].sum(-1)>0
    diag={'opportunities':int(active.sum()),'exchanges':int(((selected>0)&active).sum()),'candidates_after_keep':int(3*active.sum()),
          'exact_fallback':int(unclear[rows,1:][active].sum()),'geometry_violations':int(((lab[rows,17+selected]>lab[rows,0])&active).sum())}
    return out,(first,second),diag
def tail_and_means(z,out):
    ref=z['controls'][:,0,4:];panel=z['meta'][:,0];context=z['meta'][:,1]
    cols=[]
    for p in np.unique(panel):
        group=panel==p;subs=[]
        for c in np.unique(context[group]):
            ix=group&(context==c);loss=np.maximum(0,ref[ix]-out[ix,4:]).ravel()
            tail=max(1,int(np.ceil(len(loss)*.10)));subs.append(np.partition(loss,-tail)[-tail:].mean())
        delta=out[group,4:]-ref[group];cols.append([*out[group,:3].mean(0),np.mean(subs),np.mean(delta<-.10),out[group,3].max(),np.maximum(delta,0).mean(),np.maximum(-delta,0).mean()])
    return np.asarray(cols,dtype=float)
def tuning():
    cand=[]
    for th in CFG['cutoffs']:
        values=[]
        for split in ['development','calibration']:
            z=dataset(split)[0];o,_,diag=operate(split,'main_1111_avg',th);a=tail_and_means(z,o);b=tail_and_means(z,z['controls'][:,5]);diff=(a-b).mean(0)
            v=diff[3]+2*max(0.,diff[0]-.004)+2.5*max(0.,diff[1]-.001)+max(0.,diff[4])
            values.append(v)
            cand.append([th,split,*diff[:5],diag['exchanges']/max(1,diag['opportunities']),v])
    tab=pd.DataFrame(cand,columns=['threshold','split','unmet_diff','cost_diff','service_diff','tail_diff','harm_share_diff','changed_fraction','objective']);tab.to_csv(OUT/'candidate_selection.csv',index=False)
    best=tab.groupby('threshold').objective.max().sort_values(kind='stable').index[0]
    save_json(OUT/'lock.json',{'canonical':'main_1111_avg','threshold':float(best),'selection':'minimize the worse development/calibration tail-weighted objective; sorted threshold as tie breaker','model_hashes':{p.name:sha(p) for p in models()}})
    print('selected threshold',best,flush=True)
def ci(diff,split):
    m=len(diff);seed=int.from_bytes(hashlib.sha256(split.encode()).digest()[:4],'little');rng=np.random.default_rng(seed)
    weights=rng.multinomial(m,np.repeat(1/m,m),size=10000)/m
    boot=weights@diff
    return np.vstack([diff.mean(axis=0),np.quantile(boot,[.025,.975],axis=0)]).T
def summarize(split):
    z=dataset(split)[0];th=json.loads((OUT/'lock.json').read_text())['threshold'];bench={n:z['controls'][:,i] for i,n in enumerate(CONTROL)}
    out=dict(bench);diag=[];allmodels=models()
    if split.startswith('stress_'):allmodels=[p for p in allmodels if p.stem.startswith('main_1111_')]
    names=sorted({p.stem.rsplit('_',1)[0]+'_avg' for p in allmodels})
    for nm in names:
        y,_,d=operate(split,nm,th);out[nm]=y;diag.append([nm,*d.values()])
    if not split.startswith('stress_'):
        for p in allmodels:
            if p.stem.startswith('main_'):out[p.stem]=operate(split,p.stem,th)[0]
    for nm in ['exact_joint','frozen_exact','arbitrary_cut','single_risk','only_graph','uncertified','lower_only','upper_only','always_exact','oracle']:
        o,_,d=operate(split,'main_1111_avg',0 if nm in ('exact_joint','frozen_exact','arbitrary_cut','single_risk','only_graph') else th,nm);out[nm]=o
        if d:diag.append([nm,*d.values()])
    prim='main_1111_avg';pan={n:tail_and_means(z,o) for n,o in out.items()};metrics=['unmet','cost','service','tail','harm_share','violations','gross_help','gross_harm']
    rows=[];contrasts=[]
    for name,a in pan.items():
        for i,key in enumerate(metrics):rows.append([split,name,key,a[:,i].max() if key=='violations' else a[:,i].mean()])
        if name==prim:continue
        dd=ci(pan[prim]-a,split)
        for met,val in zip(metrics,dd):contrasts.append([split,prim,name,met,*val])
    pd.DataFrame(rows,columns=['split','method','metric','value']).to_csv(OUT/(split+'_means.csv'),index=False)
    pd.DataFrame(contrasts,columns=['split','candidate','reference','metric','candidate_minus_ref','lo','hi']).to_csv(OUT/(split+'_contrasts.csv'),index=False)
    pd.DataFrame(diag,columns=['method','opportunities','exchanges','candidates','exact_fallback','geometry_violations']).to_csv(OUT/(split+'_decisions.csv'),index=False)
    np.savez_compressed(OUT/(split+'_panels.npz'),**pan)
    print('summary',split,len(pan),flush=True)
if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='predict':predict_split(sys.argv[2],sys.argv[3] if len(sys.argv)>3 else 'all')
    elif cmd=='tune':tuning()
    elif cmd=='summary':summarize(sys.argv[2])
