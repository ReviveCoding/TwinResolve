"""Recover UTC-labelled public weather, California ISO demand/generation, and DAM LMP rows."""
from pathlib import Path
import sys,urllib.request,json,hashlib,concurrent.futures,io,time
import pandas as pd
root=Path(sys.argv[1]);root.mkdir(parents=True,exist_ok=True); rev='029d5f620b65e335c463cd433d3d556117a8a28a'
def read(url):
    for retry in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'TwinResolve archival research'}),timeout=60) as r:return r.read()
        except OSError:
            if retry==2:raise
            time.sleep(1)
tree=json.loads(read(f'https://api.github.com/repos/Morgan-Sell/caiso-price-forecast/git/trees/{rev}?recursive=1'))['tree']
urls=[]
for year,half in [(2019,'Jan_Jun'),(2019,'Jul_Dec'),(2020,'Jan_Jun')]:
    urls.append((f'eia{year}{half}','https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/'+f'EIA930_BALANCE_{year}_{half}.csv','eia'))
for year in [2019,2020]:
    urls.append((f'noaa{year}',f'https://noaa-global-hourly-pds.s3.amazonaws.com/{year}/72295023174.csv','met'))
for r in tree:
    path=r['path']
    if path.startswith('data/caiso_lmp_nodes/') and path.endswith('csv'):
        urls.append((Path(path).stem,'https://raw.githubusercontent.com/Morgan-Sell/caiso-price-forecast/'+rev+'/'+path,'price'))
def get(item):
    name,url,kind=item;b=read(url)
    assert b'<!DOCTYPE' not in b[:100] and b'<html' not in b[:100]
    f=pd.read_csv(io.BytesIO(b),low_memory=False)
    if kind=='met':
        assert {'TMP','DATE','STATION'}.issubset(f)
        val=pd.to_numeric(f.TMP.str.split(',').str[0],errors='coerce')/10
        tq=f.TMP.str.split(',').str[1];good=tq.isin(['0','1','4','5','9','C','I','M','P','R','U'])&val.between(-60,60)
        data=pd.DataFrame({'time':pd.to_datetime(f.loc[good,'DATE'],utc=True).dt.floor('h'),'temp':val[good]}).groupby('time').temp.mean().reset_index()
    elif kind=='eia':
        f=f[f['Balancing Authority'].eq('CISO')]
        data=pd.DataFrame({'time':pd.to_datetime(f['UTC Time at End of Hour'],utc=True),'demand':pd.to_numeric(f['Demand (MW)'].astype(str).str.replace(',',''),errors='coerce'),'gen':pd.to_numeric(f['Net Generation (MW)'].astype(str).str.replace(',',''),errors='coerce')})
    else:
        f=f[f.LMP_TYPE.eq('LMP')&f.MARKET_RUN_ID.eq('DAM')]
        if not len(f):raise ValueError(name)
        data=pd.DataFrame({'time':pd.to_datetime(f.INTERVALSTARTTIME_GMT,utc=True),'price':pd.to_numeric(f.MW,errors='coerce')}).groupby('time').price.mean().reset_index()
    assert len(data)>0
    return kind,data,dict(file=name,url=url,bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),rows=len(data))
with concurrent.futures.ThreadPoolExecutor(5) as ex:parts=list(ex.map(get,urls))
tables=[]
for key in ['met','eia','price']:
    t=pd.concat([d for k,d,_ in parts if k==key]);tables.append(t.groupby('time').mean())
merged=pd.concat(tables,axis=1).sort_index();merged.to_csv(root/'hourly.csv.gz')
(root/'manifest.json').write_text(json.dumps([m for _,_,m in parts],indent=2))
print(len(merged),merged.notna().sum().to_dict(),flush=True)
