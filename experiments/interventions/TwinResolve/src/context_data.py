"""Compile California balancing-authority and weather histories from dated official archives."""
import hashlib,json,concurrent.futures,urllib.request
from pathlib import Path
import pandas as pd,numpy as np
from setup_kernel import ROOT
def period(tag):
    cache=ROOT/'cache'/('eia_'+tag+'.csv');url='https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_'+tag+'.csv'
    fields=['Balancing Authority','UTC Time at End of Hour','Demand (MW)','Net Generation (MW) from Solar','Net Generation (MW) from Wind']
    with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'TwinResolve academic analysis'}),timeout=120) as stream:
        groups=[]
        for frame in pd.read_csv(stream,usecols=lambda c:c in fields,chunksize=15000,low_memory=False):
            groups.append(frame[frame[fields[0]].isin(['CISO','CISO '])])
    d=pd.concat(groups,ignore_index=True);d.to_csv(cache,index=False);print(tag,len(d),list(d.columns),flush=True);return url
def weather(year):
    u=f'https://www.ncei.noaa.gov/data/global-summary-of-the-day/access/{year}/72287493134.csv';b=urllib.request.urlopen(u,timeout=60).read()
    (ROOT/'cache'/f'noaa_{year}.csv').write_bytes(b);return u
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        a=list(pool.map(period,['2019_Jan_Jun','2019_Jul_Dec','2020_Jan_Jun','2021_Jan_Jun','2021_Jul_Dec']));b=list(pool.map(weather,[2019,2020,2021]))
    (ROOT/'inputs/context_sources.json').write_text(json.dumps(a+b,indent=2))
