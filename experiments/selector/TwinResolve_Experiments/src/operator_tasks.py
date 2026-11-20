"""Four-operation audit tasks, real Qwen frozen states, rank-16 output LoRA, and 48 paired UI actions."""
from pathlib import Path
import argparse,sys,subprocess,time,json,itertools,urllib.request,base64,io,collections,os
import numpy as np
import pandas as pd
from PIL import Image,ImageDraw,ImageFont
p=argparse.ArgumentParser();p.add_argument('phase',choices=['features','fit','vision']);p.add_argument('work',type=Path);p.add_argument('out',type=Path);p.add_argument('--server',type=Path);p.add_argument('--models',type=Path);p.add_argument('--gguf',type=Path);p.add_argument('--format',choices=['free','typed'],default='free');args=p.parse_args()
work=args.work;out=args.out;out.mkdir(exist_ok=True,parents=True)
URL='http://127.0.0.1:18481'
def post(endpoint,data):
    req=urllib.request.Request(URL+endpoint,data=json.dumps(data).encode(),headers={'Content-Type':'application/json'})
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=480) as f:return json.load(f)
    except urllib.error.HTTPError as e:raise RuntimeError(e.read()[:800]) from e
def stream_button(payload):
    # Once the non-whitespace prefix differs from all four labels, appending characters cannot yield a valid button.
    req=urllib.request.Request(URL+'/v1/chat/completions',data=json.dumps({**payload,'stream':True}).encode(),headers={'Content-Type':'application/json'})
    chars=''
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=480) as response:
        for raw in response:
            line=raw.decode().strip()
            if not line.startswith('data:'):continue
            chunk=line[5:].strip()
            if chunk=='[DONE]':break
            choices=json.loads(chunk).get('choices',[])
            if not choices:continue
            chars+=choices[0].get('delta',{}).get('content','') or ''
            if chars.strip() and chars.strip() not in ('1','2','3','4'):
                return chars.strip(),True
            if choices[0].get('finish_reason') is not None:break
    return chars.strip(),False
def server(body,visual=False):
    base=args.models/('Qwen3VL-2B-Instruct-Q4_K_M.gguf' if visual else 'Qwen3-4B-Q4_K_M.gguf')
    cmd=[str(args.server.resolve()),'-m',str(base),'--host','127.0.0.1','--port','18481','-c',('2304' if visual else '2048'),'-np',('3' if visual else '8'),'-t','3','-tb','4','-ub','512','-b','512','--cache-ram','32','--no-warmup','--no-repack','-ngl','0']
    cmd+=['--mmproj',str(args.models/'mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf'),'--image-max-tokens','256'] if visual else ['--embedding','--pooling','last']
    with (work/(('vision_engine_'+args.format+'.log') if visual else 'text_engine.log')).open('a' if visual else 'w') as log:
        proc=subprocess.Popen(cmd,stdout=log,stderr=log)
        try:
            for _ in range(120):
                if proc.poll() is not None:raise RuntimeError('server failed '+str(proc.returncode))
                try:
                    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(URL+'/health',timeout=1) as f:
                        if json.load(f).get('status')=='ok':break
                except OSError:pass
                time.sleep(1)
            body()
        finally:
            proc.terminate()
            try:proc.wait(8)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
def make_row(split,group,slot):
    rng=np.random.default_rng([61107,split,group,slot]);state=slot
    # Four differing actions per root. Arrival order, validity, and evidence availability vary.
    ask=int(rng.integers(1,4));stamp=int(rng.choice([6,8,10,12]));cut=int(rng.choice([12,15,18]));unit=rng.choice(['kWh','Wh'])
    evidence=1;updated=0;verified=0
    if state==0:
        if group%2:stamp=cut+3
        else:evidence=0
    if state==2:updated=1
    if state==3:
        if group%2:updated=verified=1
        else:evidence=0;ask=0
    due=evidence and stamp<=cut
    gold=3 if verified else (2 if updated else (1 if due else (0 if ask else 3)))
    desc=(f'evidence={evidence} time={stamp} cutoff={cut} queries={ask} updated={updated} verified={verified} unit={unit}' if split==0 else
          f'cutoff {cut}, update {updated}, verification {verified}, evidence {evidence} at {stamp}, remaining queries {ask}, units {unit}')
    return dict(split=split,root=group,slot=slot,gold=int(gold),desc=desc)
def prompt(rec):
    return 'EV audit. Choose A fetch, B update, C verify, D finish. Use evidence only by cutoff. Missing evidence and no queries: finish. Verify after update. '+rec['desc']+'. Next letter:'
def features():
    rows=[make_row(s,g,j) for s,n in [(0,36),(1,64)] for g in range(n) for j in range(4)]
    feat={};tokens={}
    import hashlib
    cache=work/'operator_cache';cache.mkdir(exist_ok=True)
    path=lambda text:cache/(hashlib.sha256(text.encode()).hexdigest()+'.npz')
    unique=list(dict.fromkeys(prompt(r) for r in rows));remaining=[]
    for text in unique:
        if path(text).exists():
            z=np.load(path(text));feat[text]=z['h'];tokens[text]=int(z['n'])
        else:remaining.append(text)
    print('cached/total:',len(feat),len(unique),flush=True)
    for i in range(0,len(remaining),8):
        batch=remaining[i:i+8]
        if i==0 and feat:batch=[next(iter(feat))]+batch
        response=post('/embedding',{'content':batch,'embd_normalize':-1})
        assert len(response)==len(batch),(len(response),len(batch))
        for text,entry in zip(batch,sorted(response,key=lambda z:z['index'])):
            h=np.asarray(entry['embedding'],dtype='float32').reshape(-1)
            if text in feat:
                corr=float(h@feat[text]/(np.linalg.norm(h)*np.linalg.norm(feat[text])))
                assert corr>.999,(corr,h.shape);print('raw/batch cosine',corr,flush=True);continue
            nt=len(post('/tokenize',{'content':text,'add_special':True})['tokens'])+1
            feat[text]=h;tokens[text]=nt;np.savez(path(text),h=h,n=nt)
        if i%32==0:print('cached',len(feat),flush=True)
    ids=[post('/tokenize',{'content':k,'add_special':False})['tokens'][0] for k in 'ABCD']
    sys.path.insert(0,str(args.gguf));from gguf import GGUFReader,dequantize
    model=GGUFReader(str(args.models/'Qwen3-4B-Q4_K_M.gguf'))
    tensor=next((x for x in model.tensors if x.name=='output.weight'),None)
    if tensor is None:tensor=next(x for x in model.tensors if x.name=='token_embd.weight')
    head=np.asarray(dequantize(np.asarray(tensor.data[ids]),tensor.tensor_type),np.float32)
    feats=np.stack([feat[prompt(r)] for r in rows]);assert feats.shape[1]==head.shape[1]
    np.savez_compressed(work/'operator_features.npz',x=feats,lg=feats@head.T,length=np.array([tokens[prompt(r)] for r in rows]))
    pd.DataFrame(rows).to_csv(out/'operator_tasks.csv.gz',index=False)
    print('distinct',len(feat),'ids',ids,'head',tensor.name,flush=True)
def fit():
    import torch
    torch.set_num_threads(2)
    s=pd.read_csv(out/'operator_tasks.csv.gz');a=np.load(work/'operator_features.npz')
    ids=np.flatnonzero(s.split.eq(0));test=np.flatnonzero(s.split.eq(1));x=torch.tensor(a['x']);raw=torch.tensor(a['lg']);y=torch.tensor(s.gold.to_numpy());length=a['length']
    x=x/(x[ids].square().mean().sqrt()+1e-8)
    base_error=(raw[ids].argmax(1)!=y[ids]).numpy()
    # Choose an attainable length multiset totaling 4096 actual nonpadding input+action tokens per update.
    lens=np.unique(length[ids]);possible=[[]]+[None]*4096
    local=np.random.default_rng(997)
    for t in range(1,4097):
        valid=[int(k) for k in lens if k<=t and possible[t-k] is not None]
        if valid:
            k=local.choice(valid);possible[t]=possible[t-k]+[k]
    assert possible[4096] is not None
    il={k:ids[length[ids]==k] for k in lens};allr=[];per=[]
    def add(name,seed,pred,nt):
        arr=pred.numpy();accuracy=(arr==s.gold.to_numpy()[test]);panels=accuracy.reshape(-1,4).mean(1)
        allr.append((name,seed,len(test),accuracy.mean(),(panels==1).mean(),nt))
        per.extend((name,seed,int(i),int(v)) for i,v in zip(test,arr))
    add('base',0,raw[test].argmax(1),0)
    for seed in [17,43,97]:
        for mode in ['random','high_error','curriculum']:
            torch.manual_seed(seed);rng=np.random.default_rng(seed);ra=torch.nn.Parameter(torch.randn(x.shape[1],16)*.006);rb=torch.nn.Parameter(torch.zeros(16,4))
            opt=torch.optim.AdamW([ra,rb],lr=.0008,weight_decay=.01);consumed=0
            for step in range(128):
                batch=[]
                for k in possible[4096]:
                    pool=il[k];err=base_error[pool];weights=np.ones(len(pool))
                    if mode!='random':weights+=((3. if mode=='high_error' else 1+3*step/127)*err)
                    if mode=='curriculum':
                        counts=np.bincount(s.gold.to_numpy()[pool],minlength=4);weights/=np.sqrt(counts[s.gold.to_numpy()[pool]])
                    batch.append(rng.choice(pool,p=weights/weights.sum()))
                consumed+=length[batch].sum();scores=raw[batch]+x[batch]@ra@rb
                loss=torch.nn.functional.cross_entropy(scores,y[batch]);opt.zero_grad();loss.backward();opt.step()
            assert consumed==524288
            with torch.no_grad():pred=(raw[test]+x[test]@ra@rb).argmax(1)
            add(mode,seed,pred,int(consumed))
    pd.DataFrame(allr,columns='mode seed tasks next_action_accuracy four_task_all_correct training_tokens'.split()).to_csv(out/'operator_summary.csv',index=False)
    pd.DataFrame(per,columns='mode seed row prediction'.split()).to_csv(out/'operator_predictions.csv.gz',index=False)
def vision():
    from concurrent.futures import ThreadPoolExecutor
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',19);rows=[];cache={}
    previous=work/('vision_checkpoint.csv' if args.format=='free' else 'vision_typed_checkpoint.csv')
    if previous.exists():rows=pd.read_csv(previous,dtype={'gold':str,'response':str,'final_state':str}).to_records(index=False).tolist()
    def case(g):
        case_rows=[]
        rng=np.random.default_rng([51439,g]);u=int(rng.integers(2,11));late=int(rng.integers(2));unit=['Wh','kWh'][g%2]
        shown=u*1000 if unit=='Wh' else u;cut=15;t=cut+4 if late else cut-3
        correct='X' if late else str(u)
        answers=['X',str(u),str(u+1),str(max(u-1,0))];rng.shuffle(answers)
        buttons='  '.join(f'{i+1}={v}' for i,v in enumerate(answers))
        record=f'EV request\nAmount: {shown} {unit}\nReceived: 10:{t:02d}    Cutoff: 10:{cut:02d}'
        im=Image.new('RGB',(420,208),'white');dr=ImageDraw.Draw(im);dr.multiline_text((12,8),record,font=font,fill='black',spacing=5)
        dr.text((12,108),'Choose a button (X = hold)',font=font,fill='black')
        for i,v in enumerate(answers):
            left=9+i*102;dr.rectangle((left,147,left+95,197),outline='black',width=2)
            dr.text((left+6,158),f'{i+1}: {v}',font=font,fill='black')
        img=io.BytesIO();im.save(img,format='PNG')
        instr='Select the numbered button for the requested integer kWh, or X if received after cutoff. Answer with the button number 1,2,3,4 only.'
        for mode in ['api_text','screen']:
            key=(mode,record,buttons)
            if key not in cache:
                content=instr+'\n'+record+'\nButtons: '+buttons if mode=='api_text' else [{'type':'text','text':instr},{'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(img.getvalue()).decode()}}]
                payload={'model':'local','messages':[{'role':'user','content':content}],'temperature':0,'max_tokens':8,'chat_template_kwargs':{'enable_thinking':False}}
                if args.format=='typed':payload.update(grammar='root ::= [1-4]',max_tokens=1)
                started=time.perf_counter()
                if args.format=='free' and g>=8 and (g%8!=0):
                    picked,early=stream_button(payload)
                else:
                    response=post('/v1/chat/completions',payload)
                    picked=response['choices'][0]['message'].get('content','').strip();early=False
                with (work/('vision_time_'+args.format+'.jsonl')).open('a') as timing:
                    timing.write(json.dumps({'pair':g,'mode':mode,'seconds':time.perf_counter()-started,'early_invalid':early})+'\n')
                cache[key]=picked
            result=cache[key];choice=int(result)-1 if result in ['1','2','3','4'] else -1
            final=answers[choice] if choice>=0 else 'invalid';case_rows.append((g,mode,shown,unit,t,cut,buttons,correct,result,final,final==correct))
        return case_rows
    cols='pair path value unit received cutoff buttons gold response final_state correct'.split()
    with ThreadPoolExecutor(max_workers=3) as pool:
        for g,pair in zip(range(len(rows)//2,48),pool.map(case,range(len(rows)//2,48))):
            rows.extend(pair);pd.DataFrame(rows,columns=cols).to_csv(previous,index=False)
            if g%6==0:print(args.format,'vision',g,flush=True)
    result_name='vision_pairs.csv' if args.format=='free' else 'vision_typed_pairs.csv'
    pd.DataFrame(rows,columns=cols).to_csv(out/result_name,index=False)
if args.phase=='features':server(features)
elif args.phase=='vision':server(vision,True)
else:fit()
