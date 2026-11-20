"""Prequential session prediction, with a separate audit of genuinely available user input."""
import argparse, ast, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]; IN=ROOT/'input'; OUT=ROOT/'results'; WORK=ROOT/'work'
SITES=('caltech','jpl'); STAGES=('train','dev','cal','test')
RISK_CUT=(175.53750000000002,21.42)
def gitblob(b):return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
def read_sessions(folder):
    frames=[]
    for r in json.loads((IN/'session_public_manifest.json').read_text()):
        path=folder/(r['site']+'_'+r['name'].replace(' ','_'));assert gitblob(path.read_bytes())==r['sha']
        d=pd.read_csv(path);start,end=r['name'].split('.')[0].split()
        for c in ['arrival','departure']:d[c]=pd.to_datetime(d[c],format='mixed',utc=True)
        d['minutes']=(d.departure-d.arrival).dt.total_seconds()/60
        end=pd.Timestamp(end,tz='America/Los_Angeles')+pd.Timedelta(days=1)
        d=d[(d.minutes>0)&(d.departure<end)].copy(); d['site']=r['site']
        d['stage']=dict(zip(('2019-05-01','2019-09-01','2020-02-01','2021-05-01'),STAGES))[start]
        frames.append(d)
    d=pd.concat(frames,ignore_index=True).drop_duplicates('session_id').reset_index(drop=True)
    a=d.arrival.dt.tz_convert('America/Los_Angeles')
    d['cell']=(a.dt.hour//3)*2+(a.dt.dayofweek>=5).astype(int)
    d['week']=(a.dt.tz_localize(None).dt.to_period('W-SUN').dt.start_time).dt.tz_localize('America/Los_Angeles').dt.tz_convert('UTC')
    d['request']=d['requested_energy (kWh)']; d['report']=d.claimed & (d.request>0)
    d['short4']=d.minutes<=240;d['early']=d.minutes<=RISK_CUT[0];d['joint']=d.early & (d.request>=RISK_CUT[1])
    return d
def table(d,target,prior=None,strength=24.):
    global_p=(d[target].sum()+.5)/(len(d)+1)
    prior=np.full(16,global_p) if prior is None else prior
    a=d.groupby('cell')[target].agg(['sum','size']).reindex(range(16),fill_value=0)
    return (a['sum'].to_numpy()+strength*prior)/(a['size'].to_numpy()+strength)
def metric(y,p):
    p=np.clip(p,1e-6,1-1e-6)
    return (p-y)**2,-(y*np.log(p)+(1-y)*np.log1p(-p))
def data_table(d):
    train=d[d.stage.eq('train')]
    # Medians for the closed-loop intervention are fit only before the 2021 assessment.
    cutoff=pd.Timestamp('2020-06-01',tz='America/Los_Angeles')
    hist=d[d.departure<cutoff].copy()
    out={}
    for kind,rows in [('caltech_fixed',train[train.site.eq('caltech')])]+[(s,hist[hist.site.eq(s)]) for s in SITES]:
        vals=[]
        for cell in range(16):
            c=rows[rows.cell==cell];rr=rows[rows.report];rc=c[c.report]
            def median(group,base,key):
                n=len(group);return (n*group[key].median()+24*base[key].median())/(n+24) if n else base[key].median()
            vals.append([median(c,rows,'minutes'),median(rc,rr,'request')])
        out[kind]=vals
    (ROOT/'locks'/'forecast_tables.json').write_text(json.dumps(out,indent=2))
def all_scores(d):
    records=[];weekly=[];locked={};bounds=[]
    alphas=(0.,.25,.50,1.)
    for target in ('short4','joint'):
        dd=d if target=='short4' else d[d.report]
        train=dd[dd.stage.eq('train')]
        base=table(train[train.site.eq('caltech')],target);pool=table(train,target)
        for site in SITES:
            tr=train[train.site.eq(site)];other=train[train.site.ne(site)]
            local=table(tr,target);shrink=table(tr,target,pool,72);cross=table(other,target)
            owner=dd[dd.site.eq(site)]
            # Evaluate development and calibration sequentially. Lock one forecast before accessing test outcomes.
            book={}
            def score_stage(stage):
                slab=owner[owner.stage.eq(stage)];parts=[]
                for week,z in slab.groupby('week',sort=True):
                    closed=owner[(owner.departure<week)&(owner.departure>=week-pd.Timedelta(days=28))]
                    recent=table(closed,target,shrink,24) if len(closed) else shrink
                    ix=z.cell.to_numpy(int);y=z[target].to_numpy(float)
                    methods={'fixed_caltech':base,'opposite_site':cross,'local_frozen':local,'pooled_shrink':shrink}
                    for alpha in alphas:methods[f'local_update_{alpha:g}']=(1-alpha)*shrink+alpha*recent
                    for method,p in methods.items():
                        br,ll=metric(y,p[ix]);parts.append((week,method,len(y),sum(y),sum(p[ix]),br.sum(),ll.sum()))
                return pd.DataFrame(parts,columns=['week','method','n','events','prob','brier_sum','logloss_sum'])
            for stage in ('dev','cal'):book[stage]=score_stage(stage)
            ranks={}
            for name in book['dev'].method.unique():
                if name in ('opposite_site','local_update_0'):continue
                ranks[name]=np.mean([v.loc[v.method.eq(name),'brier_sum'].sum()/v.loc[v.method.eq(name),'n'].sum() for v in book.values()])
            best=min(ranks,key=ranks.get);locked[f'{site}_{target}']=best
            book['test']=score_stage('test')
            for stage,b in book.items():
                for method,g in b.groupby('method'):
                    g=g.set_index('week');n=g.n.sum(); ref=b[b.method.eq('fixed_caltech')].set_index('week').loc[g.index]
                    gain=ref.brier_sum.to_numpy()-g.brier_sum.to_numpy()
                    idx=np.random.default_rng(6162).integers(0,len(g),(4000,len(g)))
                    dist=gain[idx].sum(1)/g.n.to_numpy()[idx].sum(1)
                    lo,hi=np.quantile(dist,[.025,.975])
                    records.append((site,target,stage,method,method==best,n,len(g),g.events.sum()/n,g.prob.sum()/n,g.brier_sum.sum()/n,g.logloss_sum.sum()/n,gain.sum()/n,lo,hi))
                    for w,r in g.iterrows():weekly.append((site,target,stage,method,str(w.date()),*r[['n','events','prob','brier_sum','logloss_sum']].to_list()))
            if target=='joint':
                z=d[d.site.eq(site)&d.stage.eq('test')];events=(z.report&z.joint).sum();missing_early=(~z.report&z.early).sum()
                bounds.append((site,len(z),z.report.sum(),len(z)-z.report.sum(),events,missing_early,events/len(z),(events+missing_early)/len(z)))
    pd.DataFrame(records,columns='site target stage method locked sessions weeks event_rate mean_probability brier logloss brier_gain_vs_fixed lo hi'.split()).to_csv(OUT/'site_scores.csv',index=False)
    pd.DataFrame(weekly,columns='site target stage method week n events probability_sum brier_sum logloss_sum'.split()).to_csv(OUT/'site_weeks.csv',index=False)
    pd.DataFrame(bounds,columns='site all_sessions reporters missing events early_unknown incidence_lower incidence_upper'.split()).to_csv(OUT/'population_bounds.csv',index=False)
    (ROOT/'locks'/'site_forecast_choices.json').write_text(json.dumps(locked,indent=2))
def timestamp_audit(d,rawfile):
    assert gitblob(rawfile.read_bytes())=='f00ca261f8f2de14d6797db0ce2e23ad2f691fec'
    raw=pd.read_csv(rawfile,usecols=['sessionID','connectionTime','userInputs','siteID']);assert raw.sessionID.is_unique
    idx=raw.set_index('sessionID');rows=[]
    def value_at(items,deadline,depart):
        timely=[(time,e) for time,e in items if time<=min(deadline,depart)]
        return max(timely,key=lambda t:t[0])[1] if timely else np.nan
    for site in SITES:
        for stage in STAGES:
            ss=d[d.stage.eq(stage)&d.site.eq(site)]
            subset=ss[ss.session_id.isin(idx.index)]
            arr=[]
            for z in subset.itertuples():
                rr=idx.loc[z.session_id];items=[]
                if pd.notna(rr.userInputs):
                    for e in ast.literal_eval(rr.userInputs):
                        tm=pd.to_datetime(e.get('modifiedAt'),utc=True,errors='coerce');v=e.get('kWhRequested',0)
                        if pd.notna(tm) and v is not None and np.isfinite(float(v)) and float(v)>0:items.append((tm,float(v)))
                arr.append((z.report,z.joint,z.early,z.request,z.minutes,*[value_at(items,z.arrival+pd.Timedelta(minutes=delay),z.departure) for delay in (0,5,15)]))
            a=pd.DataFrame(arr,columns='report joint early request minutes t0 t5 t15'.split())
            for delay in (0,5,15):
                col='t'+str(delay); reported=a[a.report.astype(bool)] if len(a) else a
                on=reported[col].notna();n=int(on.sum()); eligible=reported[(reported.minutes>delay)] if len(a) else a
                av=eligible[col].notna(); lab=eligible.loc[av,'joint'].astype(float)
                # Label is the eventual joint event; request information is limited to the deadline.
                concord=np.isclose(reported.loc[on,col].to_numpy(float),reported.loc[on,'request'].to_numpy(float),atol=.01).mean() if n else np.nan
                rows.append((site,stage,delay,len(ss),len(a),len(reported),n,len(eligible),int(av.sum()),concord,float(lab.mean()) if len(lab) else np.nan))
    pd.DataFrame(rows,columns='site stage minutes archive_sessions joined joined_reporters available_requested still_present_reporters available_still_present request_final_agreement eventual_joint_rate_available'.split()).to_csv(OUT/'asof_audit.csv',index=False)
def main():
    p=argparse.ArgumentParser();p.add_argument('sessions',type=Path);p.add_argument('raw',type=Path);a=p.parse_args()
    d=read_sessions(a.sessions);data_table(d);all_scores(d);timestamp_audit(d,a.raw)
if __name__=='__main__':main()
