from pathlib import Path
import re,json,urllib.request,urllib.parse,http.cookiejar,datetime
R=Path(__file__).resolve().parents[1]
def try_period(site):
    u='https://ev.caltech.edu/dataset'; op=urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
    h=op.open(u,timeout=15).read().decode()
    token=re.search(r'name="csrf_token"[^>]+value="([^"]+)',h).group(1)
    for dt in [('09/01/2021 12:00 AM','12/01/2021 12:00 AM'),('2021-09-01','2021-12-01')]:
        form={'csrf_token':token,'site':site,'start':dt[0],'end':dt[1],'min_kWh':'0','submit':'Download'}
        try:
            req=urllib.request.Request(u,data=urllib.parse.urlencode(form).encode(),headers={'Referer':u})
            with op.open(req,timeout=24) as d:
                data=d.read(); mime=d.headers.get('Content-Type'); c=d.headers.get('Content-Disposition')
            if data.lstrip()[:1] in (b'{',b'['):
                parsed=json.loads(data); rows=parsed.get('_items',parsed.get('items',[])) if isinstance(parsed,dict) else parsed
                if rows:
                    # Persist only charging variables used for research. Discard personal and authentication fields.
                    print(site,'public fields',sorted(rows[0]),flush=True)
                    keep=['connectionTime','disconnectTime','kWhDelivered','userInputs','stationID','spaceID']
                    cleaned=[{k:v for k,v in row.items() if k in keep} for row in rows]
                    (R/'data'/('source_'+site+'.json')).write_text(json.dumps(cleaned));return dict(site=site,rows=len(rows),status='success')
            print(site,dt[0],mime,len(data),c,flush=True)
        except Exception as e:print(site,dt[0],type(e).__name__,str(e)[:130],flush=True)
    return dict(site=site,status='no published rows retrieved')
if __name__=='__main__':
 from concurrent.futures import ThreadPoolExecutor
 with ThreadPoolExecutor(max_workers=2) as pool:
    for row in pool.map(try_period,['Caltech','JPL']):print(row,flush=True)
