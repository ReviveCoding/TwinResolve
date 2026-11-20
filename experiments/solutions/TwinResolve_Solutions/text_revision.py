"""Separate semantic extraction from clock arithmetic and Wh conversion on a new fixed template bank."""
import json
import re
import sys
import numpy as np
import pandas as pd
import kernel as k
import request_text as old

DIR=k.ROOT/"text_revision"
UNIT=r"\b(\d+(?:\.\d+)?)\s*(kilowatt[- ]hours?|watt[- ]hours?|kwh|wh)\b"
REL=r"\b(\d+(?:\.\d+)?)\s*(hours?|hrs?|h|minutes?|mins?)\b"
CLOCK=r"\b(\d{1,2}):(\d{2})\b"
def clean(s):
    return s.lower().replace("’","'").replace("‑","-")

def convert_energy(s):
    m=re.fullmatch(UNIT,clean(s).strip())
    if not m:return None
    return round(float(m[1])*(1000 if m[2].startswith("k") else 1))

def convert_time(s,start):
    s=clean(s).strip()
    m=re.fullmatch(CLOCK,s)
    if m:
        hm=int(m[1])*60+int(m[2]);minutes=(hm-start)%1440
        return minutes if 0<minutes<=1440 else None
    m=re.fullmatch(REL,s)
    if m:return round(float(m[1])*(60 if m[2].startswith("h") else 1))
    return None

def clause_rule(msg,start):
    s=clean(msg)
    s=re.sub(r"\b(?:disregard|ignore|not the)\b[^.;!?]*(?=[.;!?]|$)"," ",s)
    clauses=re.split(r"(?<!\d)[.;!?]|[.;!?](?!\d)|\bbut\b|\bactually\b",s)
    t=e=None
    for line in clauses:
        if re.search(r"\b(abandoned|cancelled|canceled|earlier|first estimate|previous|old slot)\b",line):continue
        for m in re.finditer(CLOCK+"|"+REL,line):
            value=convert_time(m[0],start)
            if value is not None:t=value
        if re.search(r"(battery|pack|registration|capacity|rated|usable)",line):continue
        for m in re.finditer(UNIT,line):
            val=convert_energy(m[0])
            if val is not None:e=val
    if re.search(r"(energy (still )?(tbd|undecided)|no energy request|haven't decided how much)",s):e=None
    if re.search(r"(return time (tbd|undecided)|departure is undecided|working out my return)",s):t=None
    return t,e

def span_result(reply,msg,start):
    try:
        v=json.loads(reply.strip());assert set(v)=={"departure","energy"}
        vals=[]
        for key,fn in [("departure",lambda s:convert_time(s,start)),("energy",convert_energy)]:
            item=v[key]
            if item is None:vals.append(None);continue
            if not isinstance(item,str) or clean(item).strip() not in clean(msg):return (None,None),False
            z=fn(item)
            if z is None:return (None,None),False
            vals.append(z)
        return tuple(vals),True
    except (ValueError,TypeError,AssertionError,AttributeError):return (None,None),False

def prepare():
    for t in ["direct","spans"]:(DIR/t).mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(22661189);rows=[]
    for i in range(24):
        ar=int(rng.choice([435,480,510,555,600,630]));m=int(rng.choice([60,90,120,150,180,210]))
        e=int(rng.choice([11,13,16,18,21,24]));end=old.clock(ar+m);cancel=old.clock(ar+m+45);style=i%8
        phrases=[f"Please reserve the next {m} minutes and arrange for {e} kWh.",
                 f"The vehicle lists 82 kWh usable; my request is {e*1000} watt-hours, collection at {end}.",
                 f"Leaving at {end}; I can take {e} kWh, not the {e+5} kWh on yesterday's ticket.",
                 f"The abandoned booking said {cancel}. Give me {e} kWh and use {end} instead.",
                 f"Return time TBD. My charger runs at 7 kW; deliver {e*1000} Wh.",
                 f"Collection {end}, energy still TBD; 82 kWh is rated capacity.",
                 f"I'll be back in {m/60:g} h. Use {e} kWh. My old slot at {cancel} was cancelled.",
                 f"I wrote {(e+4)*1000} Wh earlier. Actually make it {e} kWh. I'll collect at {end}."]
        msg=phrases[style]
        for method in ["direct","spans"]:
            instr=('Extract the latest actual requested energy and departure. Return only JSON: {"minutes": integer or null, "wh": integer or null}. Minutes means time after arrival. Missing fields are null. Ignore battery capacity and cancelled plans.'
                   if method=="direct" else 'Copy the final live requests verbatim. Return only JSON with "departure" and "energy" keys. For departure use the exact HH:MM or numeric duration plus unit from the message. For energy copy the exact number plus unit as a string. Use null for missing. Ignore superseded requests and battery capacity. Never compute or convert.')
            prompt=f"<|im_start|>system\n{instr}<|im_end|>\n<|im_start|>user\nArrival {old.clock(ar)}. Message: {msg} /no_think<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            (DIR/method/f"{i}.txt").write_text(prompt)
        rows.append([i,style,ar,m,e*1000,None if style==4 else m,None if style==5 else e*1000,msg])
    pd.DataFrame(rows,columns="idx template arrival actual_minutes actual_wh minutes wh text".split()).to_csv(k.DATA/"text_revision_frozen.csv",index=False)

def grade():
    a=pd.read_csv(k.DATA/"text_revision_frozen.csv");scores=[]
    for r in a.itertuples():
        direct,dvalid=old.parsed((DIR/"direct"/f"{r.idx}.out").read_text())
        reply=(DIR/"spans"/f"{r.idx}.out").read_text();span,svalid=span_result(reply,r.text,r.arrival)
        orig,_=old.rule(r.text,r.arrival);rule=clause_rule(r.text,r.arrival)
        truth=tuple(None if pd.isna(v) else int(v) for v in [r.minutes,r.wh])
        for method,pair in [("original_rules",orig),("original_qwen",direct),("clause_rules",rule),("qwen_spans",span),("span_validated_fallback",span if svalid else rule),("typed",truth)]:
            scores.append([r.idx,r.template,method,*pair,pair[0]==truth[0],pair[1]==truth[1],pair==truth,dvalid,svalid])
    d=pd.DataFrame(scores,columns="idx template method minutes wh time_correct energy_correct exact direct_schema_valid grounded_spans_valid".split())
    d.to_csv(k.DATA/"text_revision_scores.csv",index=False)
    s=d.groupby("method")[["time_correct","energy_correct","exact"]].sum().reset_index()
    s.to_csv(k.DATA/"text_revision_summary.csv",index=False)
    # Matched-pair exact binomial test by message, with the limits of shared synthetic templates reported separately.
    from scipy.stats import binomtest
    cross=d.pivot(index="idx",columns="method",values="exact");pairs=[]
    for me,ref in [("qwen_spans","original_qwen"),("clause_rules","original_rules"),("span_validated_fallback","original_rules")]:
        b=int((cross[me]&~cross[ref]).sum());c=int((~cross[me]&cross[ref]).sum())
        pairs.append([me,ref,b,c,(b-c)/len(cross),binomtest(b,b+c,.5).pvalue if b+c else 1.])
    pd.DataFrame(pairs,columns="method reference new_only_correct old_only_correct gain paired_p".split()).to_csv(k.DATA/"text_revision_pairs.csv",index=False)
    k.init();sim=[]
    for g in range(96):
        rng=np.random.default_rng([66197,g]);ix=rng.choice(24,8,replace=False);t=a.set_index("idx").loc[ix];arrival=t.arrival.to_numpy()/5
        phase=rng.integers(0,3,8);lag=rng.integers(0,3,8);soc=rng.uniform(.24,.6,8);dow=rng.integers(7)
        for method,z in d.groupby("method"):
            preds=z.set_index("idx").loc[ix]
            rows=np.column_stack([arrival,arrival+t.actual_minutes.to_numpy()/5,preds.minutes.fillna(180).to_numpy()/5,t.actual_wh.to_numpy()/1000,preds.wh.fillna(20000).to_numpy()/1000,np.full(8,32),np.full(8,28),np.full(8,.8),lag,soc,phase])
            y=k.score(rows,np.array([k.spec([0]*5,"n6")]),dow,6)[0];assert y[4]==0
            sim.append([g,method,*y[:5]])
    pd.DataFrame(sim,columns="fleet method unmet cost service peak violations".split()).to_csv(k.DATA/"text_revision_dispatch.csv",index=False)

def recheck_original():
    a=pd.read_csv(k.DATA/"requests_frozen.csv")
    results=[]
    for r in a.itertuples():
        truth=tuple(None if pd.isna(v) else int(v) for v in [r.minutes,r.wh])
        for method,pair in [("original_rules",old.rule(r.text,r.arrival)[0]),("clause_rules",clause_rule(r.text,r.arrival))]:
            results.append([r.split,r.idx,r.category,method,pair[0]==truth[0],pair[1]==truth[1],pair==truth])
    frame=pd.DataFrame(results,columns="split idx category method time_correct energy_correct exact".split())
    frame.to_csv(k.DATA/"text_revision_prior_recheck.csv",index=False)

if __name__=="__main__":
    if sys.argv[1]=="prepare":prepare()
    elif sys.argv[1]=="grade":
        grade()
        recheck_original()
    elif sys.argv[1]=="recheck":recheck_original()
    else:raise SystemExit("Use prepare, grade or recheck.")
