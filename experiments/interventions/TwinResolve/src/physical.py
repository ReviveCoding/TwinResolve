"""Train the same physical Transformer with and without a matched-donor effect loss."""
import sys,warnings
import numpy as np,pandas as pd,torch
from torch import nn
from sklearn.linear_model import Ridge
from setup_kernel import ROOT,OLD
sys.path.insert(0,str(OLD/'src'))
from patching import data
from common import interval
torch.set_num_threads(1)
def seq(x):
    return torch.tensor(np.stack([x[:,:9],np.column_stack([x[:,9:17],np.zeros(len(x))]),np.broadcast_to(np.r_[np.zeros(8),1],(len(x),9))],axis=-1),dtype=torch.float32)
class PhysicalTransformer(nn.Module):
    def __init__(self):
        super().__init__();self.inp=nn.Linear(3,24);self.pos=nn.Parameter(torch.randn(1,9,24)*.02)
        self.att=nn.TransformerEncoderLayer(24,3,48,dropout=0,batch_first=True);self.head=nn.Sequential(nn.Linear(24,32),nn.GELU(),nn.Linear(32,1))
    def encode(self,x):return self.att(self.inp(x)+self.pos)[:,-1]
    def out(self,x):return self.head(x).squeeze(-1)
def run(output_dir=None):
    output_dir = ROOT/'results' if output_dir is None else output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    x,d,y,yd,l,_=data(3072,584339,False);a,b,z,zd,lt,assign=data(1536,584340,True)
    target=zd-z;A,B=seq(x),seq(d);C,D=seq(a),seq(b);Y=torch.tensor(y/32,dtype=torch.float32);YD=torch.tensor(yd/32,dtype=torch.float32)
    feats=lambda x,d:np.column_stack([x,d,d-x])
    ridge=Ridge(alpha=2).fit(feats(x,d),yd-y).predict(feats(a,b));rows=[];effects=[];accums={}
    for seed in [17,43,97]:
        for use in [False,True]:
            torch.manual_seed(seed);rng=np.random.default_rng(seed);M=PhysicalTransformer();opt=torch.optim.AdamW(M.parameters(),lr=.002)
            for k in range(200):
                ids=rng.choice(len(Y),64);p=M.out(M.encode(A[ids]));q=M.out(M.encode(B[ids]))
                loss=.5*((p-Y[ids])**2+(q-YD[ids])**2).mean()
                if use:loss+=((q-p)-(YD[ids]-Y[ids])) .square().mean()
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(M.parameters(),1.);opt.step()
            M.eval()
            with torch.inference_mode():
                enc=lambda T:torch.cat([M.encode(v) for v in T.split(256)]).numpy()
                read=lambda t:M.out(torch.tensor(t,dtype=torch.float32)).numpy()*32
                h1,h2,ha,hb=map(enc,(A,B,C,D));ref=read(ha)
                u,s,vt=np.linalg.svd(h2-h1,full_matrices=False)
                pred={'observable_ridge':[ridge],'null':[np.zeros(len(ha))],'full_donor':[read(hb)-ref],'sham':[read(ha)-ref]}
                for rank in [1,2,4,8]:
                    v=vt[:rank];pred['rank'+str(rank)]=[read(ha+((hb-ha)@v.T)@v)-ref];rr=[]
                    for _ in range(16):
                        vv=np.linalg.qr(rng.normal(size=(24,rank)))[0];rr.append(read(ha+(hb-ha)@vv@vv.T)-ref)
                    pred['random'+str(rank)]=rr
                for name,ps in pred.items():
                    pm=np.stack(ps);e=abs(pm-target).mean(0)
                    accums.setdefault((use,name),[]).append(e)
                    for sl,idx in [('all',np.ones(len(z),bool)),('null',assign==0),('positive',target>.05),('negative',target<-.05),('large',abs(target)>.5)]:
                        rows.append([seed,use,name,sl,idx.sum(),e[idx].mean(),np.mean(abs(pm[:,idx]-target[idx])>2),np.abs(ref-z).mean()])
    for (use,name),e in accums.items():
        er=np.mean(e,0)
        for base in ['observable_ridge','full_donor','null']:
            effects.append([use,name,base,*interval(np.mean(accums[use,base],axis=0)-er)])
    pd.DataFrame(rows,columns='seed effect_loss intervention subset n effect_MAE_A gt2A forecast_MAE_A'.split()).to_csv(output_dir/'latent_physics.csv',index=False)
    pd.DataFrame(effects,columns='effect_loss intervention baseline gain lo hi'.split()).to_csv(output_dir/'latent_contrasts.csv',index=False)
if __name__=='__main__':run()
