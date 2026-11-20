"""Actual lazy observation reads, same-process API comparisons, timestamps, typed units, and SQL/Parquet parity."""
from pathlib import Path
import sys,json,time,re
import numpy as np
import pandas as pd
from fastapi import FastAPI,HTTPException
from fastapi.testclient import TestClient
from threadpoolctl import threadpool_limits
import duckdb
# The four experiment paths are intentionally identical to the factorial CLI.
import factorial as f
def run():
    A=f.args;out=A.out;tr=f.loadbank(A.upstream/'banks/train.npz')
    model=f.fit(tr,f.loadbank(A.vehicles/'train.npz')['stats'],17)
    b=f.loadbank(A.fresh/'confirmation.npz');x=b['x']
    direct,joint,_=model;app=FastAPI()
    def plan(ix,budget):
        # No unrevealed post-query features enter either model, including feature preprocessing.
        if not 0<=ix<len(x) or budget not in (4,8):raise HTTPException(422)
        base=x[ix,:,0];q=budget//2;extras=direct[1][0.].predict(base);r=np.argsort(-extras.max(-1),kind='stable')[:q]
        view=np.zeros(8,int);view[r]=1+extras[r].argmax(-1)
        alloc=np.empty((8,3));route=np.empty((8,2))
        for k in range(3):
            cases=np.flatnonzero(view==k)
            if not len(cases):continue
            obs=x[ix,cases,k]
            alloc[cases]=joint[k].predict(obs)
            route[cases]=direct[0][k].predict(obs).reshape(-1,4,2)[:,1:3,0]
        blocks=f.dp(alloc[None],budget)[0];arm=np.where(blocks==1,1+route.argmax(-1),np.choose(blocks,[0,4,3]))
        return {'views':view.tolist(),'blocks':blocks.tolist(),'arms':arm.tolist()}
    @app.get('/plan/{ix}/{budget}')
    def endpoint(ix:int,budget:int):return plan(ix,budget)
    client=TestClient(app);pred=f.predictions(model,x);lat=[];same=0
    for B in (4,8):
        v,arm,q,blocks=f.actions(pred,'learn',1,'direct',B//2,B)
        for i in range(len(x)):
            tic=time.perf_counter();response=client.get(f'/plan/{i}/{B}');lat.append(1000*(time.perf_counter()-tic));assert response.status_code==200
            ret=response.json();assert ret==dict(views=v[i].tolist(),blocks=blocks[i].tolist(),arms=arm[i].tolist());same+=1
    assert client.get('/plan/9999/8').status_code==422
    # SQL and columnar storage serve the actual executed results.
    conn=duckdb.connect();pp=pd.read_csv(out/'paired_panels.csv.gz');conn.execute('CREATE TABLE panel_input AS SELECT * FROM read_csv_auto(?,header=true)',[str(out/'paired_panels.csv.gz')])
    path=out/'paired_panels.parquet';conn.execute('COPY panel_input TO ? (FORMAT PARQUET)',[str(path)])
    delta,count=conn.execute("""SELECT avg(b.unmet-a.unmet),count(*) FROM read_parquet(?) a JOIN read_parquet(?) b USING (split,draw,panel)
      WHERE a.split='confirmation' AND a.draw='mean16' AND a.arm='Q1A1R1' AND b.arm='Q1A1R0'""",[str(path),str(path)]).fetchone()
    ref=pd.read_csv(out/'contrasts.csv').query("split=='confirmation' and draw=='mean16' and arm=='Q1A1R1' and reference=='Q1A1R0'").iloc[0].gain
    assert count==128 and abs(delta-ref)<1e-12
    # Independent evidence validation of unit, timestamps, identifier, budget; falsify one item at a time.
    def validate(rec,ix):
        if rec['panel']!=ix or rec['arrived']>rec['cutoff'] or rec['unit'] not in ('Wh','kWh') or rec['used']>rec['budget']:return None
        return rec['value']/(1000 if rec['unit']=='Wh' else 1)
    good=bad=0
    for i in range(256):
        unit=['Wh','kWh'][i%2];v=1+i%17
        row={'panel':i,'arrived':5+i%3,'cutoff':10,'value':v*(1000 if unit=='Wh' else 1),'unit':unit,'budget':4,'used':4}
        assert validate(row,i)==v;good+=1
        for field,val in [('panel',-1),('arrived',11),('unit',''),('used',5)]:
            assert validate(dict(row,**{field:val}),i) is None;bad+=1
    (out/'serving_audit.json').write_text(json.dumps(dict(API_batch_pairs=same,unique_groups=len(x),HTTP_p50_ms=float(np.median(lat)),HTTP_p95_ms=float(np.quantile(lat,.95)),parquet_rows=len(pp),SQL_primary=delta,SQL_pairs=count,valid_evidence=good,invalid_evidence_rejected=bad,network='same process TestClient'),indent=2))
with threadpool_limits(limits=1):run()
