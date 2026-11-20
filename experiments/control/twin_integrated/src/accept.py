"""Train causal acceptance observers without latent labels. Ampere classes are only used for evaluation."""
from run_config import *
torch=neural_runtime()
from torch import nn
from sklearn.ensemble import HistGradientBoostingClassifier
import pandas as pd,pickle
LEVEL=np.arange(4,33,4,dtype='f'); L=torch.tensor(LEVEL)
def generate(split,n,seed):
    rng=np.random.default_rng(seed);state=rng.choice(8,n,p=[.055,.08,.11,.15,.19,.17,.14,.105])
    x=np.zeros((n,6,4),dtype='f');original=state.copy();prev=np.zeros(n);qenergy=np.zeros(n)
    ttype=rng.choice([0,1,2],n,p=[.32,.52,.16])
    if split=='steady':ttype[:]=0
    if split=='taper':ttype[:]=1
    if split=='recovery':ttype[:]=2
    for k in range(6):
        dtime=rng.choice([.5,1,2],n,p=[.15,.65,.2])
        probs=[.03,.12,.10,.14,.12,.19,.10,.20] if split!='low_pilot' else [.18,.50,.14,.08,.04,.03,.02,.01]
        p=rng.choice(LEVEL,n,p=probs).astype('f')
        if k: # state transition occurs before observing at this time
            fall=(ttype==1)&(rng.random(n)<np.clip(.07+.30*qenergy/(1+qenergy)*dtime,.015,.65))
            rise=(ttype==2)&(rng.random(n)<.22*dtime)
            state=np.clip(state-fall.astype(int)+rise.astype(int),0,7)
        actual=np.minimum(LEVEL[state],p)
        if split=='lag':actual=np.minimum(actual,np.where(k,.60*p+.40*prev,p))
        sd=1.5 if split=='noise' else .55
        obs=np.maximum(0,actual+rng.normal(0,sd,n));missing=rng.random(n)<(.52 if split=='missing' else .12)
        x[:,k,0]=p;x[:,k,1]=np.where(missing,0,obs);x[:,k,2]=~missing;x[:,k,3]=dtime
        prev=p.copy();qenergy+=dtime*actual/24
    finalp=rng.choice(LEVEL,n);y=np.clip(np.minimum(finalp,LEVEL[state])+rng.normal(0,.55,n),0,40)
    return x,finalp.astype('f'),y.astype('f'),state
def emission(p,y,censored=True,sd=1.3):
    means=torch.minimum(p[...,None],L) if censored else L.expand(*p.shape,8)
    return .94*torch.exp(-.5*((y[...,None]-means)/sd)**2)+.06/8
def features(x,clock):
    p,o,m,dt=x.unbind(-1)
    lo=torch.where(m>0,torch.maximum(torch.zeros_like(o),o-1),0)
    hi=torch.where((m>0)&(o<p-1.25),o+1.25,32.)
    a=dt*lo.clamp(0,24)/24; b=dt*hi.clamp(0,24)/24
    return torch.stack((p/32,o/32,m,dt/3,a/3 if clock else 0*a,b/3 if clock else 0*b),-1)
class Observer(nn.Module):
    def __init__(self,kind='filter',c=1,t=1):
        super().__init__();self.kind=kind;self.c=bool(c);self.t=t;H=12
        self.prior=nn.Parameter(torch.zeros(8))
        self.lstm=nn.LSTM(6,H,batch_first=True);self.gru=nn.GRUCell(6,H);self.decay=nn.Parameter(torch.zeros(H))
        self.conv=nn.Sequential(nn.Conv1d(6,H,3,padding=2),nn.Tanh(),nn.Conv1d(H,H,2,padding=1))
        self.to_state=nn.Linear(H,8);self.transition=nn.Linear(H,64);self.gate=nn.Linear(H,1)
        self.constant=nn.Parameter(torch.eye(8)*2);self.gate.bias.data.fill_(-2.)
    def forward(self,x):
        n=len(x);f=features(x,self.t);mask=x[:,:,2];base=self.prior.softmax(0).expand(n,-1)
        if self.kind=='gru_d':
            h=x.new_zeros((n,12));gap=x.new_zeros(n);carry=x.new_zeros(n)
            for j in range(6):
                gap=(1-mask[:,j])*(gap+x[:,j,3]); h=h*torch.exp(-gap[:,None]*torch.nn.functional.softplus(self.decay))
                v=f[:,j].clone();carry=torch.where(mask[:,j]>0,v[:,1],carry*torch.exp(-gap*.25))
                v[:,1]=carry;h=self.gru(v,h)
            return self.to_state(h).softmax(-1)
        if self.kind=='tcn':
            h=self.conv(f.transpose(1,2))[:,:,:6];return self.to_state(h[:,:,-1]).softmax(-1)
        h=self.lstm(f)[0] if self.kind not in ('em','hmm') else None
        if self.kind=='vanilla':return self.to_state(h[:,-1]).softmax(-1)
        tr=self.transition(h).reshape(n,6,8,8).softmax(-1) if self.kind=='filter' else None
        e=emission(x[:,:,0],x[:,:,1],self.c)
        for j in range(6):
            if j and self.kind=='filter':
                eta=self.gate(h[:,j-1]).sigmoid()
                base=(1-eta)*base+eta*(base[:,None]@tr[:,j-1]).squeeze(1)
            elif j and self.kind=='hmm':base=base@self.constant.softmax(-1)
            base=base*torch.where(mask[:,j,None]>0,e[:,j],torch.ones_like(e[:,j]));base=base/base.sum(-1,keepdim=True)
        return base
def tensor_data(a):return [torch.as_tensor(v) for v in a]
def train(model,data,seed,epochs=10):
    x,p,y,_=tensor_data(data);gen=torch.Generator().manual_seed(seed)
    optim=torch.optim.Adam(model.parameters(),lr=.006)
    for ep in range(epochs):
        for ix in torch.randperm(len(x),generator=gen).split(128):
            posterior=model(x[ix]);allowed=emission(p[ix],y[ix],model.c);loss=-(posterior*allowed).sum(-1).clamp_min(1e-10).log().mean()
            optim.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),3);optim.step()
    return model.eval()
def infer(model,x):
    with torch.no_grad():return torch.cat([model(a) for a in torch.tensor(x,dtype=torch.float32).split(512)]).numpy()
def state_name(c,t,seed):return f'filter_{c}_{t}_{seed}'
def restore(kind,c,t,seed,name=None):
    m=Observer(kind,c,t);m.load_state_dict(torch.load(W/((name or state_name(c,t,seed))+'.pt'),weights_only=True));return m.eval()
def score(prob,state,p,y):
    mean=prob@LEVEL;cdf=np.cumsum(prob,1);lo=LEVEL[(cdf>=.10).argmax(1)];hi=LEVEL[(cdf>=.90).argmax(1)]
    ob=emission(torch.tensor(p),torch.tensor(y)).numpy()
    return [np.abs(mean-LEVEL[state]).mean(),-np.log(np.maximum(1e-10,prob[np.arange(len(prob)),state])).mean(),
            ((lo<=LEVEL[state])&(LEVEL[state]<=hi)).mean(),(hi-lo).mean(),-np.log(np.maximum(1e-10,(ob*prob).sum(1))).mean()]
def boost_features(x):return features(torch.tensor(x),1).numpy().reshape(len(x),-1)
def boosted(train):
    x,p,y,_=train;yweight=emission(torch.tensor(p),torch.tensor(y)).numpy();feat=boost_features(x)
    prior=yweight/yweight.sum(1,keepdims=True);rows=np.repeat(feat,8,axis=0);target=np.tile(np.arange(8),len(feat))
    for _ in range(2):
        b=HistGradientBoostingClassifier(max_iter=30,max_leaf_nodes=12,l2_regularization=1,max_bins=48,random_state=17)
        b.fit(rows,target,sample_weight=prior.ravel());prior=yweight*b.predict_proba(feat);prior/=prior.sum(1,keepdims=True)
    return b
def main():
    data=generate("train",CFG["acceptance_train"],49000);splits=['steady','taper','recovery','low_pilot','lag','noise','missing']
    test={k:generate(k,1024,49011+i) for i,k in enumerate(splits)};records=[]
    def record(name,seed,pred):
        for key,a in test.items():records.append([name,seed,key,*score(pred(a[0]),a[3],a[1],a[2])])
    for seed in CFG['model_seeds']:
        for c in [0,1]:
            for t in [0,1]:
                torch.manual_seed(seed);m=train(Observer('filter',c,t),data,seed)
                torch.save(m.state_dict(),W/(state_name(c,t,seed)+'.pt'));record('filter_c%d_t%d'%(c,t),seed,lambda x:infer(m,x))
        for kind,c,t in [('vanilla',0,0),('vanilla',1,0),('gru_d',1,1),('tcn',1,1)]:
            torch.manual_seed(seed);m=train(Observer(kind,c,t),data,seed)
            name=f'{kind}_{c}_{t}_{seed}';torch.save(m.state_dict(),W/(name+'.pt'));record(f'{kind}_{c}_{t}',seed,lambda x:infer(m,x))
        print('accept seed',seed,flush=True)
    for kind in ['em','hmm']:
        torch.manual_seed(17);m=train(Observer(kind,1,0),data,17,12);torch.save(m.state_dict(),W/(kind+'.pt'));record(kind,0,lambda x:infer(m,x))
    b=boosted(data);(W/'boost.pkl').write_bytes(pickle.dumps(b));record('censored_boost',0,lambda x:b.predict_proba(boost_features(x)))
    pd.DataFrame(records,columns=['method','seed','condition','mae_A','nll','coverage80','width_A','obs_nll']).to_csv(OUT/'acceptance.csv',index=False)
if __name__=='__main__':main()
