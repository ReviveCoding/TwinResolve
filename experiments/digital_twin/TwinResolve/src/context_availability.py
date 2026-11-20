"""Inspect historical archives and as-of fields before using external inputs."""
import concurrent.futures
import csv
import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

URLS={
    'NOAA_METAR_via_IEM':'https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?station=BUR&data=tmpf&data=sknt&data=metar&year1=2019&month1=5&day1=1&year2=2019&month2=5&day2=3&tz=Etc%2FUTC&format=onlycomma&latlon=no&elev=no&missing=M&trace=T&direct=no&report_type=3',
    'CAISO_DAM_SCE':'https://oasis.caiso.com/oasisapi/SingleZip?queryname=PRC_LMP&startdatetime=20190501T07:00-0000&enddatetime=20190503T07:00-0000&version=12&market_run_id=DAM&node=DLAP_SCE-APND&resultformat=6',
    'CAISO_outlook_demand':'https://www.caiso.com/outlook/SP/History/20190501/demand.csv',
    'CAISO_outlook_generation':'https://www.caiso.com/outlook/SP/History/20190501/fuelsource.csv',
}

def probe(entry):
    key,url=entry
    out={'source':key,'url':url}
    try:
        with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'TwinResolve academic backtest'}),timeout=15) as r:
            data=r.read(2_000_000);out['status']=r.status
        out['sha256']=hashlib.sha256(data).hexdigest()
        if data.startswith(b'PK'):
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                out['members']=z.namelist()
                data=z.read(z.namelist()[0])
        lines=data.decode('utf8',errors='replace').splitlines()
        out['header']=lines[0][:240];out['example']=next((v[:180] for v in lines[1:] if v.strip()),'')
        out['archive_rows']=len(lines)-1
    except Exception as e:out['fetch_error']=str(e)[:190]
    return out

if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(probe,URLS.items()))
    Path('results/context_archive_audit.json').write_text(json.dumps(rows,indent=2))
