from pathlib import Path
import pandas as pd,numpy as np,json,hashlib
R=Path(__file__).resolve().parents[1];D=R/'data';O=R/'results'
past=json.loads((R.parent/'twin_dl_nov20/package/data/public_trace_manifest.json').read_text());cur=json.loads((D/'raw_selection.json').read_text());old={x['path'] for x in past};new={x['path'] for x in cur};assert not old&new
field=np.load(D/'field_fresh.npz');out={'new_trace_files':len(new),'archived_trace_files':len(old),'overlap_exact_paths':len(old&new),'new_source_minmax':{},'field_roles':{},'site_timing':{},'NREL':{}}
for site,group in pd.DataFrame(cur).groupby('site'):out['new_source_minmax'][site]=[group.date.min(),group.date.max()]
for role in np.unique(field['role']):
 ix=field['role']==role;out['field_roles'][str(role)]={'events':int(ix.sum()),'sessions':len(set(field['trace'][ix])),'weeks':len(set(field['week'][ix]))}
nrel=pd.read_csv(D/'NREL.csv');t=pd.to_datetime(nrel.start_date_time,format='mixed',errors='coerce')
out['NREL']=dict(raw_rows=len(t),valid_arrival_timestamps=int(t.notna().sum()),min=str(t.min()),max=str(t.max()),prior_test_last='2021-10-11',eligible_after_prior_test=int((t.dt.normalize()>pd.Timestamp('2021-10-11')).sum()))
for s in ('Caltech','JPL'):
 a=pd.DataFrame(json.loads((D/('source_'+s+'.json')).read_text()));start=pd.to_datetime(a.connectionTime,utc=True,format='mixed').dt.tz_convert('America/Los_Angeles');valid=start.dt.date>=pd.Timestamp('2021-09-01').date()
 out['site_timing'][s]=dict(portal_rows=len(a),after_prior_date_local=int(valid.sum()),min=str(start[valid].min()),max=str(start[valid].max()),weeks=len(set(start[valid].dt.tz_localize(None).dt.to_period('W'))))
size=json.load(open(D/'size_lock.json'));out['synthetic_panels']=size;out['synthetic_unique_test_sessions']={k:n*128 for k,n in zip(['normal','stress'],size['panels'])}
out['synthetic_unique_sessions_total']=sum(out['synthetic_unique_test_sessions'].values())
out['input_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(D.glob('cohort_*.npz'))}
(O/'support_audit.json').write_text(json.dumps(out,indent=2))
