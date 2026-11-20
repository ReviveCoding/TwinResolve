"""Reproducible anonymous prompt grouping. No raw responses or named profiles enter deliverables."""
import hashlib,json,re
from pathlib import Path
import numpy as np,pandas as pd
from setup_kernel import ROOT
R=ROOT/'cache'
def hashnum(key):return int.from_bytes(hashlib.sha256(str(key).encode()).digest()[:8],'big')
def nrel():
    df=pd.read_csv(R/'NREL.csv');cols=['request_entry_time','expected_departure','start_date_time','end_date_time']
    for name in cols:df[name]=pd.to_datetime(df[name],format='mixed',errors='coerce')
    df=df.dropna(subset=cols).drop_duplicates(['driverId','station','start_date_time','end_date_time']).copy()
    df['reported']=(df.expected_departure-df.start_date_time).dt.total_seconds()/60
    df['dwell']=(df.end_date_time-df.start_date_time).dt.total_seconds()/60
    df=df[(df.request_entry_time<=df.start_date_time)&(df.request_entry_time>=df.start_date_time-pd.Timedelta(hours=24))&(df.reported>0)&(df.reported<=1440)&(df.dwell>0)&(df.dwell<=1440)&df.kwh_requested.between(.1,150)].copy().reset_index(drop=True)
    df['y']=(df.dwell+30<df.reported).astype(int);df['past']='unknown'
    for uid,g in df.groupby('driverId'):
        z=g.sort_values('end_date_time');ix=np.searchsorted(z.end_date_time.to_numpy(),g.start_date_time.to_numpy(),side='left')
        vals=z.y.to_numpy()
        df.loc[g.index,'past']=[('often' if vals[max(0,a-12):a].mean()>=.5 else 'seldom') if a>=3 else 'unknown' for a in ix]
    df['daypart']=np.where(df.start_date_time.dt.hour<10,'before10','after10')
    df['plan']=np.where(df.reported<300,'short','long')
    df['cut']=np.select([df.start_date_time<'2020-03-01',df.start_date_time<'2021-01-01'],['train','cal'],default='test')
    df['group']=df.start_date_time.dt.to_period('W').astype(str)
    df['promptkey']=['EV|'+a+'|'+b+'|'+c for a,b,c in zip(df.daypart,df.plan,df.past)]
    return df
TASKS={'QID196':('pick the small tray or the large tray in the repeated marble task','small tray','large tray'),'QID192':('choose the first guaranteed million or the second lottery in the repeated Allais task','guaranteed million','lottery'),'QID193':('choose between an 11% chance of one million and a 10% chance of five million','11% chance of one million','10% chance of five million'),'QID184':('drive to another store to save a small amount on the expensive jacket','yes','no'),'QID183':('drive to another store to save the same small amount on an inexpensive calculator','yes','no')}
def people():
    a=pd.read_csv(R/'wave1_3_response.csv').set_index('pid');b=pd.read_csv(R/'wave4_response.csv').set_index('pid')
    rows=[]
    for pid in a.index.intersection(b.index):
        fold=hashnum('tw-resolve-split-20|'+str(pid))%10;cut='train' if fold<6 else 'cal' if fold<8 else 'test'
        for key in TASKS:
            prev=a.at[pid,key];now=b.at[pid,key]
            if prev not in [1,2] or now not in [1,2]:continue
            aux=a.at[pid,'QID196'] if key!='QID196' else a.at[pid,'QID184']
            aux=0 if pd.isna(aux) else int(aux)
            rows.append((key,int(prev),aux,int(now==1),cut,str(hashnum('cluster|'+str(pid))),f'H|{key}|{int(prev)}|{aux}'))
    return pd.DataFrame(rows,columns=['task','prev','aux','y','cut','group','promptkey'])
def prompt(key,reverse=False):
    k=key.split('|')
    if k[0]=='EV':
        _,day,plan,past=k
        features=f"Workplace EV session. Arrival {'before' if day=='before10' else 'at or after'} 10 a.m. Driver reports a stay {'under' if plan=='short' else 'of at least'} five hours. Previous completed sessions ended 30 minutes early: {past}."
        query='Will the plug-in session end more than 30 minutes before the stated departure?'
        opts=['yes','no']
    else:
        _,task,prev,aux=k;query,opt1,opt2=TASKS[task];opts=[opt1,opt2]
        extra='Prior marble choice' if task!='QID196' else 'Prior jacket choice'
        features=f'A survey participant is repeating the same question in a later wave. Prior answer: {opts[int(prev)-1]}. {extra}: '+({'0':'unknown','1':'option one','2':'option two'}[aux])+'.'
        query='Predict which response they will select: '+query+'.'
    if reverse:opts=opts[::-1]
    return '<|im_start|>user\nPredict a single choice using only the provided history.\n'+features+'\n'+query+'\nA: '+opts[0]+'\nB: '+opts[1]+'\nAnswer with A or B only. /no_think<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
def prepare():
    dst=R/'prompts';dst.mkdir(exist_ok=True);d1=people();d2=nrel();keys=sorted(set(d1.promptkey)|set(d2.promptkey));listing=[]
    for key in keys:
        for order in [0,1]:
            i=len(listing);(dst/f'{i}.txt').write_text(prompt(key,order));listing.append([i,key,order])
    pd.DataFrame(listing,columns=['index','promptkey','reverse']).to_csv(R/'prompt_index.csv',index=False)
    print('unique prompts',len(listing),'retest responses',len(d1),'EV requests',len(d2),flush=True)
if __name__=='__main__':prepare()
