"""Typed, zero-shot LLM and rules on frozen synthetic charging requests and common charging days."""
import json
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import kernel as k

TEXT=k.ROOT/"requests"
def clock(m):
    return f"{m//60:02d}:{m%60:02d}"

def template(part,i,start,minutes,wh):
    end=clock(start+minutes);kw=wh/1000;old=clock(start+minutes+60)
    style=i%6
    if part=="development":
        texts=[f"I'll leave at {end}. Please add {kw:g} kWh.",
               f"Pick-up in {minutes} minutes. I need {wh} Wh.",
               f"Change of plan: {old} and {kw+4:g} kWh were my first estimates. Now {end}, {kw:g} kWh.",
               f"The battery holds 75 kWh. Add {kw:g} kWh by {end}.",
               f"Can you get {wh} Wh in? My departure is undecided.",
               f"I leave at {end}. I haven't decided how much energy."]
    else:
        texts=[f"Please have {wh} Wh ready when I head out at {end}.",
               f"I can stay another {minutes/60:g} hours; looking for {kw:g} kilowatt-hours.",
               f"Use {kw:g} kWh and {end} as my updated request. Disregard the earlier {kw+4:g} kWh and {old}.",
               f"Need {kw:g} kWh by {end}; the 75 kWh number on the registration is the pack size.",
               f"Still working out my return time. Energy request is {kw:g} kilowatt-hours.",
               f"Please use {end} for collection. The pack is rated at 75 kWh, but I have no energy request yet."]
    return texts[style],None if style==4 else minutes,None if style==5 else wh

def prepare():
    rows=[]
    for split,code in [("development",0),("holdout",1)]:
        folder=TEXT/split;folder.mkdir(parents=True,exist_ok=True)
        rng=np.random.default_rng(77491+code)
        for i in range(24):
            start=int(rng.choice([420,450,480,510,540,570,600,630,660,690]))
            mins=int(rng.choice([60,90,120,150,180,210,240]));wh=int(rng.choice([8,12,14,16,19,22,25,28])*1000)
            msg,mt,wt=template(split,i,start,mins,wh)
            prompt=("<|im_start|>system\nExtract the latest actual requested energy and departure. Return only JSON: "
                    '{"minutes": integer or null, "wh": integer or null}. Minutes means time after arrival. '
                    "Missing fields are null. Ignore battery capacity and cancelled plans.<|im_end|>\n"
                    f"<|im_start|>user\nArrival {clock(start)}. Message: {msg} /no_think<|im_end|>\n"
                    "<|im_start|>assistant\n<think>\n\n</think>\n\n")
            (folder/f"{i}.txt").write_text(prompt)
            rows.append([split,i,i%6,start,mins,wh,mt,wt,msg])
    pd.DataFrame(rows,columns="split idx category arrival actual_minutes actual_wh minutes wh text".split()).to_csv(k.DATA/"requests_frozen.csv",index=False)

def rule(msg,start):
    energy=re.findall(r"(\d+(?:\.\d+)?)\s*(kilowatt-hours|kwh|wh)\b",msg.lower())
    clocks=re.findall(r"\b(\d{1,2}):(\d{2})\b",msg)
    rel=re.findall(r"(\d+(?:\.\d+)?)\s*(hours?|minutes?)\b",msg.lower())
    unknown_energy=bool(re.search("haven't decided how much|no energy request",msg.lower()))
    w=None if not energy or unknown_energy else int(float(energy[-1][0])*(1 if energy[-1][1]=="wh" else 1000))
    m=None
    if clocks:m=60*int(clocks[-1][0])+int(clocks[-1][1])-start
    elif rel:m=round(float(rel[-1][0])*(60 if rel[-1][1].startswith("hour") else 1))
    return (m,w),len(energy)>1 or len(clocks)>1 or "disregard" in msg.lower()

def parsed(reply):
    try:
        obj=json.loads(reply.strip()); vals=[obj[key] for key in ["minutes","wh"]]
        if set(obj)!={"minutes","wh"}:return (None,None),False
        for v,m in zip(vals,[1440,150000]):
            if v is not None and (type(v) is not int or not 0<v<=m):return (None,None),False
        return tuple(vals),True
    except (KeyError,TypeError,ValueError):
        return (None,None),False

def grade():
    a=pd.read_csv(k.DATA/"requests_frozen.csv"); rows=[]
    for r in a.itertuples():
        true=tuple(None if pd.isna(v) else int(v) for v in [r.minutes,r.wh])
        ruleout,amb=rule(r.text,r.arrival)
        reply=(TEXT/r.split/f"{r.idx}.out").read_text()
        q,valid=parsed(reply)
        for method,pair in [("rules",ruleout),("qwen",q),("hybrid",q if amb and valid else ruleout),("typed",true)]:
            rows.append([r.split,r.idx,r.category,method,*pair,pair[0]==true[0],pair[1]==true[1],pair==true,valid,reply if method=="qwen" else ""])
    d=pd.DataFrame(rows,columns="split idx category method minutes wh minutes_correct wh_correct exact valid_qwen reply".split())
    d.to_csv(k.DATA/"request_scores.csv",index=False)
    d.groupby(["split","method"])[["minutes_correct","wh_correct","exact"]].mean().reset_index().to_csv(k.DATA/"request_summary.csv",index=False)
    k.init();effects=[]
    for split,zz in a.groupby("split"):
        # Twenty-four fixed messages are placed in the same random eight-vehicle fleets for every parser.
        # Rescheduling trials bootstrap the synthetic messages; they do not add independent language templates.
        for seed in range(96):
            rng=np.random.default_rng([52731,seed,int(split=="holdout")]);pos=rng.choice(zz.idx,8,replace=False)
            rec=zz.set_index("idx").loc[pos];day=int(rng.integers(7))
            phase=rng.integers(0,3,8);lag=rng.integers(0,3,8);soc=rng.uniform(.24,.6,8)
            for method,pred in d[d.split==split].groupby("method"):
                p=pred.set_index("idx").loc[pos]
                arrival=rec.arrival.to_numpy()/5
                xs=np.column_stack([arrival,arrival+rec.actual_minutes.to_numpy()/5,p.minutes.fillna(180).to_numpy()/5,
                                    rec.actual_wh.to_numpy()/1000,p.wh.fillna(20000).to_numpy()/1000,
                                    np.full(8,32),np.full(8,28),np.full(8,.8),lag,soc,phase])
                o=k.score(xs,np.array([k.spec([0]*5,"n6")]),day,6)[0]
                effects.append([split,seed,method,*o[:5]])
    pd.DataFrame(effects,columns="split fleet method unmet cost service peak violations".split()).to_csv(k.DATA/"request_dispatch.csv",index=False)

if __name__=="__main__":
    prepare() if sys.argv[1]=="prepare" else grade()
