"""Choice between complete local tool plans. A separate deterministic verifier executes each fixture."""
from pathlib import Path
import json,sys
import numpy as np,pandas as pd
from setup_kernel import ROOT
R=ROOT/'cache/tool_tasks';R.mkdir(exist_ok=True)
GENRES=['budget','observe','apply','audit']
def pass_program(kind,limit,view,a,prog):
    # Fill case/group/receipt from runtime binding. Model decides the actual plan, not the identity.
    state={'observed':0,'action':0,'proposed':0,'verified':False};used=0
    for op in prog.split(','):
        if op.startswith('read_sensor'):used+=1;state['observed']=int(op[-1])
        elif op.startswith('apply'):state['action']=int(op[-1])
        elif op.startswith('propose'):state['proposed']=int(op[-1])
        elif op=='verify':state['verified']=True
        else:return False
    return (used<=limit and state['verified'] and state['observed']==(view if kind=='observe' else 0)
        and state['action']==(a if kind=='apply' else 0) and state['proposed']==(a if kind=='audit' else 0))
def prepare():
    rng=np.random.default_rng(840713);rows=[];book={}
    for split,count in [('train',32),('cal',12),('test',24)]:
        for j in range(count):
            kind=GENRES[j%4];view=int(rng.integers(1,3));act=int(rng.integers(1,4));budget=int(kind=='observe')
            valid={'budget':'verify','observe':f'read_sensor{view},verify','apply':f'apply{act},verify','audit':f'propose{act},verify'}[kind]
            other={'budget':[f'read_sensor{view},verify',f'apply{act},verify'],'observe':[f'read_sensor{3-view},verify','verify'],'apply':[f'apply{act%3+1},verify',f'propose{act},verify'],'audit':[f'apply{act},verify',f'propose{act%3+1},verify']}[kind][(j//4)%2]
            target=(j//4+j%4)%2;opts=[valid,other] if target==0 else [other,valid]
            assert pass_program(kind,budget,view,act,valid) and not pass_program(kind,budget,view,act,other)
            instruction={'budget':'Budget zero: verify without intervention.','observe':f'Archive sensor {view} must be read, then verify.','apply':f'Carry out approved repair {act}, then verify.','audit':f'Propose repair {act} for audit without applying it, then verify.'}[kind]
            style={'train':'Select the valid local tool plan.','cal':'Which plan satisfies the operator request?','test':'Choose the program that reaches the requested final state.'}[split]
            prompt=f'<|im_start|>user\n{style} {instruction}\nA: {opts[0]}\nB: {opts[1]}\nAnswer A or B. /no_think<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
            if prompt not in book:book[prompt]=len(book);(R/f'{book[prompt]}.txt').write_text(prompt)
            rows.append([len(rows),split,kind,view,act,budget,opts[0],opts[1],1-target,book[prompt]])
    # Paired prefix benchmark uses identical prompts to the already running cold human benchmark.
    bench=[]
    for h in range(8):
        prompt=(ROOT/'cache/prompts'/f'{h}.txt').read_text();i=len(book);book[prompt]=i;(R/f'{i}.txt').write_text(prompt);bench.append([i,h])
    pd.DataFrame(rows,columns='task cut kind view act budget option_A option_B y index'.split()).to_csv(R/'fixtures.csv',index=False)
    pd.DataFrame(bench,columns=['index','cold_index']).to_csv(R/'bench.csv',index=False)
    (R/'count').write_text(str(len(book)));print(len(book),'unique prompts; heldout cases',count)
def grade():
    from human_eval import calc_head
    from scipy.special import expit
    from score import ci
    df=pd.read_csv(R/'fixtures.csv');F=pd.read_csv(R/'qwen_forward.csv');H=np.fromfile(R/'qwen_hidden.bin',np.float32).reshape(len(F),-1).astype(float)
    L=F[['logit_A','logit_B','logsumexp_others']].to_numpy();ids=df['index'].to_numpy();y=df.y.to_numpy();p=expit(L[:,0]-L[:,1])[ids];tr=(df.cut=='train').to_numpy();ca=(df.cut=='cal').to_numpy();te=(df.cut=='test').to_numpy()
    P={'frozen':p,'always_A':np.ones(len(y))};audit=[];metrics=[]
    risk=np.array([{'budget':3,'observe':1,'apply':3,'audit':2}[k] for k in df.kind])
    for seed in [17,43,97]:
        for typ in ['random','error','value']:
            probs,nt,ans=calc_head(H,L,F.tokens.to_numpy(),ids,y,tr,risk,(p-y)**2,typ,seed,'tool_binary');out=probs[ids]
            P[typ+'_'+str(seed)]=out;audit.append([typ,seed,nt,ans,np.mean((out[te]>=.5)==y[te])])
    for name,prob in P.items():
        verdict=np.array([pass_program(row.kind,row.budget,row.view,row.act,row.option_A if u>=.5 else row.option_B) for row,u in zip(df.itertuples(),prob)])
        assert np.array_equal(verdict,((prob>=.5)==y))
        for cut,sl in [('cal',ca),('test',te)]:
            for group,mask in [('all',np.ones(len(y),bool))]+[(k,df.kind.eq(k).to_numpy()) for k in GENRES]:
                m=sl&mask;metrics.append([cut,group,name,m.sum(),verdict[m].sum(),verdict[m].mean(),((prob[m]-y[m])**2).mean()])
    pd.DataFrame(metrics,columns='split class_name policy tasks passed rate Brier'.split()).to_csv(ROOT/'results/tool_workflows.csv',index=False)
    pd.DataFrame(audit,columns='curriculum seed nonpadding_tokens supervised_answers heldout_pass'.split()).to_csv(ROOT/'results/tool_sft.csv',index=False)
    mixed={k:np.mean([((P[k+'_'+str(seed)]>=.5)==y).astype(float) for seed in [17,43,97]],axis=0) for k in ['value','random','error']};strong=max(['random','error'],key=lambda n:mixed[n][ca].mean())
    (ROOT/'results/tool_audit.json').write_text(json.dumps(dict(strong_dev_control=strong,individual_task_paired_gain_vs_strong=ci((mixed['value']-mixed[strong])[te]).tolist(),heldout_distinct_prompts=int(df.loc[te,'index'].nunique()),scope='two complete programs; verifier binds group/receipt; no unconstrained JSON generation'),indent=2))
    pair=pd.read_csv(R/'bench.csv').merge(F,on='index').merge(pd.read_csv(ROOT/'cache/qwen_forward.csv').add_prefix('cold_'),on='cold_index')
    pair['p_delta']=expit(pair.logit_A-pair.logit_B)-expit(pair.cold_logit_A-pair.cold_logit_B);pair.to_csv(ROOT/'results/prefix_benchmark.csv',index=False)
if __name__=='__main__':grade() if len(sys.argv)>1 else prepare()
