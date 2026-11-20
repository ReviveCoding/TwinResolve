"""Quantify how much the token-length matching actually moves the curriculum distribution."""
import numpy as np,pandas as pd
from scipy.special import expit
from tool_tasks import R
from full_sft import batches
from setup_kernel import ROOT
def main():
    d=pd.read_csv(R/'fixtures.csv');o=pd.read_csv(R/'qwen_forward.csv');ix=d['index'].to_numpy();y=d.y.to_numpy();tr=d.cut.eq('train').to_numpy()
    p=expit(o.logit_A-o.logit_B).to_numpy()[ix];risk=np.array([{'budget':3,'observe':1,'apply':3,'audit':2}[k] for k in d.kind]);rows=[]
    for s in [17,43,97]:
        seq={k:np.concatenate(list(batches(ix,y,tr,o.tokens.to_numpy(),risk,(p-y)**2,k,s))) for k in ['random','error','value']}
        for k,v in seq.items():
            n=len(v);cnt=np.bincount(ix[v],minlength=len(o))/n;ref=np.bincount(ix[seq['random']],minlength=len(o))/n
            rows.append([s,k,n,len(np.unique(ix[v])),(v==seq['random']).mean(),.5*abs(cnt-ref).sum(),(risk[v]).mean(),((p[v]-y[v])**2).mean()])
    pd.DataFrame(rows,columns='seed curriculum responses unique_training_prompts identical_sample_position_vs_random prompt_TV_vs_random mean_value mean_initial_Brier'.split()).to_csv(ROOT/'results/curriculum_overlap.csv',index=False)
if __name__=='__main__':main()
