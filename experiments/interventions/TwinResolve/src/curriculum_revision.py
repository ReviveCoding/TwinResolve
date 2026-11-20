"""Preserve total tokens and response count while independently varying task value."""
import itertools,json,sys
import numpy as np,pandas as pd
from scipy.special import expit
from full_sft import batches,fit
from tool_tasks import R,GENRES,pass_program
from setup_kernel import ROOT
from score import ci

D=ROOT/'cache/tool_revision'
def prepare():
    D.mkdir(exist_ok=True);rows=[];sent=set();rng=np.random.default_rng(741862)
    for i in range(32):
        kind=GENRES[i%4];act=int(rng.integers(1,4));sensor=int(rng.integers(1,3));rev=(i//4+i%4)%2
        text={'budget':f'Ticket {8100+i}: no observations and no modification; record a verification.', 'observe':f'Ticket {8100+i}: obtain archived sensor {sensor} and complete verification.', 'apply':f'Ticket {8100+i}: implement repair {act} under authorization and complete verification.','audit':f'Ticket {8100+i}: submit repair {act} as a proposal only and verify.'}[kind]
        right={'budget':'verify','observe':f'read_sensor{sensor},verify','apply':f'apply{act},verify','audit':f'propose{act},verify'}[kind]
        wrong={'budget':f'read_sensor{sensor},verify' if i//4%2 else f'apply{act},verify','observe':'verify' if i//4%2 else f'read_sensor{3-sensor},verify','apply':f'propose{act},verify' if i//4%2 else f'apply{act%3+1},verify','audit':f'apply{act},verify' if i//4%2 else f'propose{act%3+1},verify'}[kind]
        a,b=(wrong,right) if rev else (right,wrong);s='<|im_start|>user\nExamine two command sequences for a local charging service. Which produces exactly the requested state? '+text+'\nA: '+a+'\nB: '+b+'\nSelect a single letter. /no_think<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
        assert s not in sent;sent.add(s);(D/f'{i}.txt').write_text(s);rows.append([i,kind,int(kind=='observe'),sensor,act,a,b,1-rev])
    pd.DataFrame(rows,columns='index kind budget view act option_A option_B y'.split()).to_csv(D/'fixtures.csv',index=False)
def revised(orig,ids,tokens,units,score,kind,seed):
    if kind=='random':return orig
    candidates=np.array(list(itertools.product(units,repeat=3)));individual=(score-score[units].mean())/max(1e-9,score[units].std())
    lengths=tokens[ids]+1;weights=2*individual[candidates].mean(1);sums=lengths[candidates].sum(1);pools={}
    for k in np.unique(sums):
        group=candidates[sums==k];w=weights[sums==k];p=np.exp(w-w.max());pools[k]=(group,p/p.sum())
    rng=np.random.default_rng(seed+(4391 if kind=='error' else 9173));all_rows=[]
    for base in orig:
        order=rng.permutation(len(base));out=base.copy()
        for j in range(0,len(order)-2,3):
            ix=order[j:j+3];group,p=pools[lengths[base[ix]].sum()];out[ix]=group[rng.choice(len(p),p=p)]
        assert len(out)==len(base) and lengths[out].sum()==lengths[base].sum()==4096;all_rows.append(out)
    return all_rows
def train():
    df=pd.read_csv(R/'fixtures.csv');o=pd.read_csv(R/'qwen_forward.csv');n=int(df['index'].max())+1;ids=df['index'].to_numpy();y=df.y.to_numpy()
    H=np.fromfile(R/'qwen_hidden.bin','f',count=n*2560).reshape(n,2560);Z=np.memmap(R/'head_logits_151936.f32','f',mode='r',shape=(n,151936))
    tr=df.cut.eq('train').to_numpy();ca=df.cut.eq('cal').to_numpy();te=df.cut.eq('test').to_numpy();tok=o.tokens.to_numpy()
    frozen=expit(Z[:,32]-Z[:,33])[ids];risk=np.array([{'budget':3,'observe':1,'apply':3,'audit':2}[k] for k in df.kind]);err=(frozen-y)**2;rows=[]
    for seed in [17,43,97]:
        orig=list(batches(ids,y,tr,tok,risk,err,'random',seed));m=np.concatenate(orig);ref=np.bincount(ids[m],minlength=n)/len(m)
        for kind in ['random','error','value']:
            ss=revised(orig,ids,tok,np.flatnonzero(tr),err if kind=='error' else risk,kind,seed)
            ix=np.concatenate(ss);cnt=np.bincount(ids[ix],minlength=n)/len(ix)
            p,na,rank=fit(H,Z,ids,y,'revised_'+kind,seed,ss);v=(p[ids]>=.5)==y
            rows.append([seed,kind,sum((tok[ids[z]]+1).sum() for z in ss),na,rank,(m==ix).mean(),.5*abs(cnt-ref).sum(),risk[ix].mean(),err[ix].mean(),v[ca].mean(),v[te].mean()])
    z=pd.DataFrame(rows,columns='seed curriculum tokens answers numerical_rank identical_positions prompt_TV mean_priority mean_training_error dev_pass old_test_pass'.split());z.to_csv(ROOT/'results/revised_sft_training.csv',index=False)
    ctrl=max(['random','error'],key=lambda k:z[z.curriculum.eq(k)].dev_pass.mean())
    assert z[z.curriculum.eq('value')].prompt_TV.min()>.02
    (ROOT/'locks/curriculum_control.json').write_text(json.dumps({'selected_dev_control':ctrl,'value_TV_min':z[z.curriculum.eq('value')].prompt_TV.min()},indent=2))
def grade():
    d=pd.read_csv(D/'fixtures.csv');o=pd.read_csv(D/'qwen_forward.csv');assert len(d)==len(o)==32
    H=np.fromfile(D/'qwen_hidden.bin','f').reshape(32,2560);base=(o.logit_A-o.logit_B).to_numpy();y=d.y.to_numpy();P={};out=[];individual=[]
    for k in ['frozen','random','error','value']:
        verdicts=[]
        for s in ([0] if k=='frozen' else [17,43,97]):
            diff=base
            if k!='frozen':
                with np.load(R/f'full_sft_revised_{k}_{s}.npz') as w:diff=base+(H@w['A'])@(w['B_letters'][:,0]-w['B_letters'][:,1])
            pred=expit(diff);v=np.array([pass_program(r.kind,r.budget,r.view,r.act,r.option_A if p>=.5 else r.option_B) for r,p in zip(d.itertuples(),pred)])
            assert np.array_equal(v,(pred>=.5)==y);verdicts.append(v)
            individual.extend([[k,s,r.index,r.kind,bool(g),float(p)] for r,g,p in zip(d.itertuples(),v,pred)])
            out.append([k,s,len(d),v.sum(),v.mean(),((pred-y)**2).mean()])
        P[k]=np.mean(verdicts,0)
    ctrl=json.loads((ROOT/'locks/curriculum_control.json').read_text())['selected_dev_control']
    pd.DataFrame(out,columns='curriculum seed tasks passed pass_rate Brier'.split()).to_csv(ROOT/'results/revised_sft_confirmation.csv',index=False)
    pd.DataFrame(individual,columns='curriculum seed task kind verified prob_A'.split()).to_csv(ROOT/'results/revised_sft_cases.csv',index=False)
    (ROOT/'results/revised_sft_audit.json').write_text(json.dumps({'new_unique_prompts':len(d),'strong_control':ctrl,'gain_vs_frozen':ci(P['value']-P['frozen']).tolist(),'gain_vs_dev_control':ci(P['value']-P[ctrl]).tolist()},indent=2))
if __name__=='__main__':{'prepare':prepare,'train':train,'grade':grade}[sys.argv[1]]()
