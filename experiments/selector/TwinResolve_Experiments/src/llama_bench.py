"""CPU llama.cpp with four actual clients, deterministic slot allocation, and explicit prefix cache reset."""
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from urllib.request import Request, urlopen

import numpy as np

from serving_prompts import inputs


def api(port, route, data=None):
    req = Request(f'http://127.0.0.1:{port}{route}', data=None if data is None else json.dumps(data).encode(), headers={'Content-Type':'application/json'})
    with urlopen(req, timeout=180) as response:
        return json.loads(response.read())


def main():
    weights, engine, out, log = map(Path, sys.argv[1:5]); port=18577
    cmd = [str(engine), '-m', str(weights), '--host', '127.0.0.1', '--port', str(port), '-c','1024','-np','4','-t','2','-tb','2','-b','224','-ub','224','--no-warmup','--no-repack','-ngl','0','--cache-ram','0','--slots']
    env = dict(os.environ, LD_LIBRARY_PATH=str(engine.resolve().parent)+':'+os.environ.get('LD_LIBRARY_PATH',''))
    with tempfile.TemporaryDirectory() as cache_dir, log.open('w') as fp:
        proc=subprocess.Popen(cmd+['--slot-save-path',cache_dir], stdout=fp,stderr=fp,env=env)
        try:
            for _ in range(100):
                if proc.poll() is not None:
                    raise RuntimeError(f'Native server exited {proc.returncode}')
                try:
                    if api(port,'/health').get('status')=='ok':break
                except OSError: time.sleep(1)
            else:raise TimeoutError('CPU llama.cpp startup timeout')
            def run_one(spec):
                slot, prompt, reuse=spec
                start=time.perf_counter()
                r=api(port,'/completion',{'prompt':prompt,'id_slot':slot,'temperature':0,'n_predict':2,'ignore_eos':True,'cache_prompt':reuse,'seed':17})
                assert r['tokens_predicted']==2
                return time.perf_counter()-start, r
            run_one((0,'EV charging audit.',False))
            # Interleave cache settings within each workload and reverse order on the second repeat.
            outputs={enabled:out/f'llama_gguf_{"on" if enabled else "off"}.json' for enabled in (False,True)}
            rows={k:json.loads(v.read_text()) if v.is_file() else [] for k,v in outputs.items()}
            for shared in [True,False]:
                prompts=inputs(shared)
                for conc in [1,4]:
                    for repeat in range(2):
                        for reuse in ([False,True] if repeat==0 else [True,False]):
                            if any(r['shared']==shared and r['concurrency']==conc and r['repeat']==repeat for r in rows[reuse]):continue
                            for slot in range(4): api(port,f'/slots/{slot}?action=erase',{})
                            start=time.perf_counter();obs=[]
                            with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
                                for j in range(0,4,conc):
                                    obs.extend(pool.map(run_one,[(idx, prompts[j+idx],reuse) for idx in range(min(conc,4-j))]))
                            elapsed=time.perf_counter()-start;dur=np.asarray([v[0] for v in obs]);responses=[v[1] for v in obs]
                            row=dict(shared=shared,cache=reuse,concurrency=conc,repeat=repeat,requests=len(obs),elapsed=elapsed,requests_s=len(obs)/elapsed,output_tokens_s=8/elapsed, p50_batch_wall_s=float(np.median(dur)),p95_batch_wall_s=float(np.quantile(dur,.95)),first_token_s=None,input_tokens=sum(v['tokens_evaluated'] for v in responses),output_tokens=8,cached_tokens=sum(v['timings'].get('cache_n',0) for v in responses),responses=[v['content'] for v in responses])
                            rows[reuse].append(row);outputs[reuse].write_text(json.dumps(rows[reuse],indent=2));print(shared,conc,repeat,reuse,round(elapsed,2),flush=True)
        finally:
            proc.terminate()
            try:proc.wait(timeout=15)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()


if __name__=='__main__':main()
