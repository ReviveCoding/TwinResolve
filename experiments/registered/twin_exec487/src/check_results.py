"""Verify status accounting, pairing, raw trace identity and constraint invariants before publishing."""
from pathlib import Path
import json,hashlib,numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1];D=R/'data';O=R/'results';F=R/'delivery'
def main():
 correction=json.load(open(O/'legacy_energy_balance_verified.json'));assert correction['completed_regimes']==2 and correction['double_precision_check_tolerance']<1e-6 and correction['max_abs_change_original_mean_unmet_or_cost']<1e-6
 L=pd.read_csv(O/'execution_ledger.csv');reg=json.load(open(D/'registry.json'));assert [r['id'] for r in reg['cells']]==L.cell_id.tolist()
 assert len(L)==L.cell_id.nunique()==487 and L.family.nunique()==15
 counts=L.status.value_counts().to_dict();assert counts=={'limited_execution':328,'matched_execution':123,'no_eligible_data':33,'requires_prospective_site':2,'archive_reference_only':1},counts
 measured=L[L.status.isin(['limited_execution','matched_execution'])]
 assert len(measured)==451 and measured.score.notna().all() and np.isfinite(measured.score).all()
 missing=L[~L.cell_id.isin(measured.cell_id)];assert missing.score.isna().all()
 native=pd.read_csv(O/'native_independent.csv');nats=pd.read_csv(O/'native_stress_episodes.csv');pair=pd.read_csv(O/'native_independent_paired_days.csv');p0=pd.read_csv(O/'native_episodes.csv')
 assert (native.groupby('id').panel.nunique()==48).all() and native.groupby('id').ngroups==6 and len(native)==288
 assert len(pair)==96*11 and pair.groupby(['env','panel']).arm.nunique().eq(11).all()
 assert sorted(nats.groupby('id').size().tolist())==[16]*16 and len(p0)==96
 assert (native.fallback==0).all() and (nats.fallback==0).all() and (p0.fallback==0).all()
 assert L[L.cell_id.str.match(r'B\.(normal|stress)\.(ASAQC|ASAPM|sustainMPC)$')].source.eq('native_independent.csv').all()
 assert L[(L.family=='S')&(L.arm=='ASAQC')].source.eq('native_stress_episodes.csv').all()
 assert L[(L.family.isin(['B','S']))&(L.arm=='FULL')].source.str.contains('FULLintegrated').all()
 assert L[(L.family=='C')&(L.arm.str.startswith('FULL_'))].source.str.contains('FULLintegrated').all()
 assert L[L.family=='Q'].source.str.contains('Qv2_').all() and L[L.family=='G'].source.str.contains('GraphNet_|Repair_',regex=True).all()
 assert (measured.issued_violations.dropna()==0).all() and (p0.violations==0).all() and (nats.violations==0).all()
 for src in measured.source:
    cases=[src] if '{0,1,2}' not in src else [src.replace('{0,1,2}',str(i)) for i in range(3)]
    assert all((O/f).is_file() for f in cases),src
 panel_count=0
 for row in measured.itertuples():
    if not row.source.startswith('panel/'):continue
    z=np.mean([np.load(O/row.source.replace('{0,1,2}',str(i)))['panels'] for i in range(3)],0) if '{0,1,2}' in row.source else np.load(O/row.source)['panels']
    assert len(z)==int(row.n) and abs(z[:,0].mean()-row.score)<1e-5 and np.all(np.isfinite(z[:,:3])) and np.all(z[:,4]==0),row.cell_id
    panel_count+=1
 c=pd.read_csv(O/'contrasts_integrated.csv');assert set(c.contrast)=={q['id'] for q in reg['named_contrasts']} and c.gain.notna().sum()==44
 assert set(c[c.gain.isna()].contrast)=={'release.normal.ASAQC.FULL','release.stress.ASAQC.FULL'}
 a=json.load(open(O/'archive_reproduction.json'));assert all(v==0 for k,v in a.items() if k!='legacy_kernel_cases') and a['legacy_kernel_cases']==1536
 assert all(x['raw_max_abs_difference']==0 for x in json.load(open(O/'archive_tariff.json')).values())
 assert len([k for k in json.load(open(O/'upstream.json')) if k['pass_']])==9
 ef=pd.read_csv(O/'field.csv');assert ef.id.is_unique and len(ef)==48
 for env,expected in [('futureWeeks',(49,9,4,28)),('unseenSite',(4816,698,85,2111)),('transferJPL',(6237,310,25,1751))]:
    s=ef[ef.id.str.startswith('F.'+env+'.')];assert len(s)==16 and len(s[['n_events','n_sessions','n_weeks','five_min_n']].drop_duplicates())==1
    assert tuple(s[['n_events','n_sessions','n_weeks','five_min_n']].iloc[0])==expected
 manifest=json.load(open(D/'raw_selection.json'));old=json.load(open(R/'archive/data/public_trace_manifest.json'));assert not {x['path'] for x in manifest}&{x['path'] for x in old}
 for x in manifest:
    p=D/'raw'/(x['digest']+'.gz');a=p.read_bytes();assert hashlib.sha1(b'blob '+str(len(a)).encode()+b'\0'+a).hexdigest()==x['git']
 assert len(manifest)==1624 and len(old)==201
 site_s=pd.read_csv(O/'site_native_qc_solves.csv');assert len(site_s)==6 and site_s.violations.eq(0).all() and (site_s.source_solves>0).all();guard=pd.read_csv(O/'historical_release_guards.csv');assert len(guard)==12 and max(guard.old_parity_kWh.max(),guard.integrated_parity_kWh.max())<5e-5
 field=pd.read_csv(O/'site_days.csv.gz');assert field.groupby(['id','date']).target.nunique().eq(2).all() and field.issued_violations.eq(0).all()
 co=json.load(open(D/'size_lock.json'));assert co['panels']==[3212,3927]
 assert pd.read_csv(O/'exploratory_results.csv').candidate.nunique()==4
 oo=pd.read_csv(O/'oracle_instances.csv');assert np.all(oo.full_opt+1e-6>=oo.relaxation) and np.all(oo.online_opt+1e-6>=oo.full_opt)
 st=pd.read_csv(O/'stochastic_snapshot.csv');roll=pd.read_csv(O/'rolling_joint_reference.csv');assert len(st)==12 and st.feasible.all() and len(roll)==32 and roll.feasible.all()
 gg=json.load(open(O/'graph_native_checks.json'));assert len(gg)==12 and max(v[-1] for v in gg)<1e-5
 F.mkdir(exist_ok=True);L.to_csv(F/'TwinResolve_487_Execution_Ledger.csv',index=False,encoding='utf-8-sig')
 agg={'registry_cells':487,'families':15,'status_counts':counts,'numerical_rows':len(measured),'withheld_or_archive':len(missing),'large_cohort_panel_artifact_rows_checked':panel_count,'unique_synthetic_sessions':128*sum(co['panels']),'raw_field_files_blob_verified':len(manifest),'prior_files_overlap':0,'named_contrasts':len(c),'paired_full_cohort_contrasts':int(c.gain.notna().sum()),'native_reference_policy_days':len(native),'additional_first_panel_policy_days':len(p0),'native_stress_policy_days':len(nats),'native_policy_solver_calls':int(native.solves.sum()+p0.solves.sum()+nats.solves.sum()),'native_solver_fallbacks':int(native.fallback.sum()+p0.fallback.sum()+nats.fallback.sum()),'issued_feeder_phase_violations_across_checked_rows':0,'stochastic_MILP_snapshots':12,'rolling_stochastic_MILP_decisions':32,'rolling_time_limit_feasible_solutions':int((roll.solver_status==1).sum()),'gnn_CPP_Torch_max_abs_difference':max(v[-1] for v in gg),'small_oracle_instances':int(oo.groupby('id').size().iloc[0]*2),'public_fixture_passes':9,'real_timed_site_upstream_QC_solves':int(site_s.source_solves.sum()),'real_timed_site_QC_singletons_closed_form':int(site_s.analytical_singletons.sum()),'old4h_individual_harm_panels':sum(co['panels']),'old4h_integrated_individual_replay_max_panel_parity_kWh':float(max(guard.old_parity_kWh.max(),guard.integrated_parity_kWh.max()))}
 (O/'verification.json').write_text(json.dumps(agg,indent=2));print(json.dumps(agg),flush=True)
if __name__=='__main__':main()
