"""Replay a complete two-intervention decision tree using the archived controller."""
from run_config import *
import engine as e
import kernel as k
from concurrent.futures import ProcessPoolExecutor
from functools import partial
CONTROL=["v2_4h","matched_4h","uniform_4h","neutral_6h","tariff_6h","mix_draw","mix_expectation","sLLF_raw","sLLF_constrained","no_query","blind_query","learned_query","late_query","timely_query","perfect_input_mpc"]
def metrics(o,n):
    out=np.zeros(12);out[:4]=o[[0,1,2,4]];out[4:4+n]=o[8:8+n]
    return out
def make_day(data):
    rows,pars,dow,mix=data
    xs=e.design(rows,int(dow));n=len(rows)
    zer=np.zeros((int(xs[:,1].max())-int(xs[:,0].min()),8))
    def original(m,rule,mode=0,mat=xs):
        p=np.asarray(k.spec(pars[m],rule));return e.run(mat,p,k.RULES[rule][0],zer,zer,limit=0,mode=mode)
    control=np.zeros((len(CONTROL),12));base,rb,*_=original(0,"n4")
    controls=[base,original(2,"n4")[0],original(3,"n4")[0],original(0,"n6")[0],original(0,"h6q6")[0]]
    specs=[(0,"h4_price"),(0,"h6_price"),(1,"h6_price")]
    choices=[original(m,r) for m,r in specs];chosen,rt=choices[mix][:2];controls.append(chosen)
    controls.append(sum(w*o[0] for w,o in zip([.6198332248075243,.20568630160728132,.17448047358519436],choices)))
    controls.extend([original(0,"n4",i)[0] for i in (1,2)])
    controls.extend([original(m,"h6_price")[0] for m in [4,5,6,7,8]])
    # Perfect reported dwell/demand only for a diagnostic; achieved energy is determined by original physics.
    truth=xs.copy();truth[:,2]=xs[:,1]-xs[:,0];truth[:,4]=xs[:,3]
    originalp=np.zeros(5);originalp[4]=pars[0,4]
    controls.append(e.run(truth,k.spec(originalp,"n6"),6,zer,zer,limit=0)[0])
    for i,o in enumerate(controls):control[i]=metrics(o,n)
    m,rule=specs[mix];h=k.RULES[rule][0];p=np.array(k.spec(pars[m],rule))
    s=np.zeros((5,8,32),np.float32);moves=np.zeros((5,4,8),np.int8);leaf=np.zeros((4,4,12))
    def replay(prefix):
        return e.run(xs,p,h,rb,rt,acts=prefix,limit=2,gap=CFG['min_gap_slots'])
    rootout,_,s[0],moves0,ev=replay([]);moves[0]=moves0
    np.testing.assert_allclose(rootout[:8+n],chosen[:8+n],atol=1e-9,rtol=0)
    for i in range(4):
        if i and np.any(np.all(moves[0,:i]==moves[0,i],axis=1)):
            alt=int(np.where(np.all(moves[0,:i]==moves[0,i],axis=1))[0][0]);s[1+i]=s[1+alt];moves[1+i]=moves[1+alt];leaf[i]=leaf[alt];continue
        o,_,s[1+i],second,ev=replay([i]);moves[1+i]=second;leaf[i,0]=metrics(o,n)
        for j in range(1,4):
            same=np.where(np.all(second[:j]==second[j],axis=1))[0]
            if len(same):leaf[i,j]=leaf[i,same[0]];continue
            o=replay([i,j])[0];leaf[i,j]=metrics(o,n)
    assert leaf[:,:,3].max()==0
    np.testing.assert_allclose(leaf[0,0],control[5],atol=1e-9)
    return s,moves,leaf.astype('f'),control.astype('f')
def build(name):
    z=np.load(DATA/(name+'_worlds.npz'));ns=z['n'] if 'n' in z else [8]*len(z['dow'])
    jobs=[(f[:n],p,d,int(m[4])) for f,p,d,m,n in zip(z['fleets'],z['theta'],z['dow'],z['meta'],ns)]
    with ProcessPoolExecutor(max_workers=4,initializer=e.init) as pool:r=list(pool.map(make_day,jobs,chunksize=8))
    arrays=[np.stack([row[i] for row in r]) for i in range(4)]
    np.savez_compressed(DATA/(name+'_tree.npz'),s=arrays[0],d=arrays[1],leaf=arrays[2],controls=arrays[3],meta=z['meta'],n=ns)
    print(name,len(jobs),int((arrays[0][:,0,:,0].sum(-1)>0).sum()),flush=True)
if __name__=='__main__':
    for split in sys.argv[1:] or list(CFG['splits']):build(split)
