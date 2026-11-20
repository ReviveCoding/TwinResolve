"""Select by hash within week, without checking outcomes prior to selection."""
import pandas as pd, re, json, hashlib, os, pathlib, urllib.request, urllib.parse, concurrent.futures as cf, datetime
R=pathlib.Path(__file__).resolve().parents[1];D=R/'data'/'raw';D.mkdir(exist_ok=True)
manifest=R/'data'/'raw_selection.json'; commit='abb7cf15cc7108913e965d4375cc7270d532b65f'
if not manifest.exists():
    records=json.load(open('/tmp/twin-exec487/treepaths.json'))
    historic=json.loads((R.parent/'twin_dl_nov20/package/data/public_trace_manifest.json').read_text())
    excluded={r['path'] for r in historic};last=max(re.search(r'\d{4}-\d{2}-\d{2}T',v)[0][:-1] for v in excluded)
    allrows=[]
    for path,git,sz in records:
        if not path.endswith('.csv.gz') or path in excluded:continue
        site=path.split('/')[1];date=re.search(r'\d{4}-\d{2}-\d{2}T',path)[0][:-1]
        if site=='caltech' and date<=last:continue
        if site=='jpl' and date<=last:continue
        week=(pd.Timestamp(date)-pd.Timedelta(days=pd.Timestamp(date).weekday())).date().isoformat()
        key=hashlib.sha256(('TR-F-20261120|'+path).encode()).hexdigest()
        allrows.append(dict(path=path,site=site,date=date,week=week,digest=key[:20],git=git,size=sz))
    rows=pd.DataFrame(allrows).sort_values('digest').groupby(['site','week']).head(14)
    # Only historical signal observations count toward the factual availability audit.
    rows=rows.sort_values(['site','week','digest']);manifest.write_text(rows.to_json(orient='records'))
rows=json.loads(manifest.read_text())
def get(a):
    f=D/(a['digest']+'.gz')
    if f.is_file():return
    target='https://raw.githubusercontent.com/tongxin-li/ACN-Data-Static/'+commit+'/'+urllib.parse.quote(a['path'])
    for delay in range(3):
        try:
            with urllib.request.urlopen(target,timeout=18) as res: b=res.read()
            if hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()!=a['git']:raise ValueError('hash')
            f.write_bytes(b);return
        except Exception as e:last=e
    return a['digest'],str(last)
with cf.ThreadPoolExecutor(max_workers=12) as ex:
    errs=[v for v in ex.map(get,rows) if v]
print('rows',len(rows),'successful',len(rows)-len(errs),'errors',errs[:3],flush=True)
