"""Retrieve the official CC0 session fields and deterministic office trace sample."""
from run_config import *
from urllib import request,parse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import time,gzip,pandas as pd
def get(url):
    for i in range(4):
        try:
            with request.urlopen(request.Request(url,headers={"User-Agent":"TwinResolve academic EV research"}),timeout=35) as r:return r.read()
        except Exception:
            if i==3:raise
            time.sleep(1+i)
def main():
    base='https://services.arcgis.com/ePKBjXrBZ2vEEgWd/arcgis/rest/services/Electric_Vehicle_Charging_Station_Data/FeatureServer/0/query?'
    def qry(params):return json.loads(get(base+parse.urlencode({'f':'json',**params})))
    ids=sorted(qry({'where':'1=1','returnIdsOnly':'true'})['objectIds'])
    chunks=[ids[i:i+250] for i in range(0,len(ids),250)]
    fields='ObjectId2,Station_Name,Start_Date___Time,End_Date___Time,Energy__kWh_'
    def fetch(chunk):
        r=qry({'where':f'ObjectId2 BETWEEN {chunk[0]} AND {chunk[-1]}','outFields':fields,'returnGeometry':'false','orderByFields':'ObjectId2'})
        return [v['attributes'] for v in r['features']]
    with ThreadPoolExecutor(6) as ex: rows=[r for sub in ex.map(fetch,chunks) for r in sub]
    df=pd.DataFrame(rows);assert df.ObjectId2.nunique()==len(ids)==len(df)
    df.to_csv(DATA/'boulder.csv.gz',index=False)
    print('Boulder',len(df),flush=True)
def office():
    commit='abb7cf15cc7108913e965d4375cc7270d532b65f'; path="time series data/office_01/Parking_Lot_01"
    url='https://api.github.com/repos/tongxin-li/ACN-Data-Static/contents/'+parse.quote(path)+'?ref='+commit
    top=json.loads(get(url)); files=[x for x in top if x['name'].endswith('.csv.gz')]
    # First API listing is capped. Choose by a preset hash, independent of values.
    chosen=sorted(files,key=lambda x:hashlib.sha256(('pht-office-v1'+x['name']).encode()).hexdigest())[:64]
    sub=DATA/'office';sub.mkdir(exist_ok=True)
    def one(x):
        raw=get(x['download_url'])
        assert hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()==x['sha']
        (sub/(x['sha']+'.gz')).write_bytes(raw)
        return {k:x[k] for k in ['name','sha','download_url']}
    with ThreadPoolExecutor(6) as ex:r=list(ex.map(one,chosen))
    save_json(DATA/'office_manifest.json',r);print('office',len(r),flush=True)
if __name__=='__main__':
    with ThreadPoolExecutor(2) as ex:
        for f in [ex.submit(main),ex.submit(office)]:f.result()
