"""Independent arithmetic checks for the reported diagnostic conclusions."""
from pathlib import Path
import json,argparse
import numpy as np,pandas as pd

def validate(p,project,work):
    v=pd.read_csv(p/'vehicle_slices.csv'); m=pd.read_csv(p/'component_slices.csv'); s=pd.read_csv(p/'vehicle_reconciliation.csv')
    tree=pd.read_csv(p/'tree_leaf_cross_baselines.csv');h=pd.read_csv(p/'whole_panel_budget_mixture.csv')
    assert len(v)==1141 and len(m)==384 and v.p_modifier.notna().sum()==1106 and m.p_modifier.notna().sum()==368
    assert s.max_abs_panel_difference.max()<.0000032 and s.groupby('regime').n.first().sum()==7139
    reg_total=[]; guard=[];audit=[]
    for r,reg in enumerate(('normal','stress')):
        H=np.load(project/'cache'/f'3_{r}_legacy_H0735.npy'); N=len(H)*128; reg_total.append(N)
        allv=np.concatenate([np.load(path)['v'] for path in sorted(work.glob(f'r{r}_p*.npz'))]);names=json.loads((work/'vehicle_manifest.json').read_text())['models']
        full=allv[:,:,:,names.index('FULLintegrated'),:].astype('d');old=allv[:,:,:,names.index('old4h'),:].astype('d')
        assert full.shape==H.shape and np.isfinite(full).all() and (full>=0).all()
        x=v[(v.regime==reg)&(v.reference=='H0735')];base=x[x.dimension=='all'].iloc[0];delta=H-full
        assert abs(base.gain_kWh-delta.mean())<2.e-8 and N==base.sessions
        assert abs(base.gross_gain_kWh-base.gross_loss_kWh-base.gain_kWh)<2.e-10
        assert abs((full-old>.1).mean()-[.24490,.23764][r])<.00005
        dat=np.load(project/'data'/f'cohort_3_{r}.npz')['day']
        a=dat[...,0];e=dat[...,1];other=((a[..., :,None]>=a[...,None,:])&(a[..., :,None]<e[...,None,:])).sum(-1)-1
        for key,mm in {'morning_light':(a<120)&(other<=1),'peak_short':(a>=192)&(a<252)&(dat[...,2]<48),'small_long':(dat[...,4]<12)&(dat[...,2]>=96)}.items():
            z=x[x.level==key].iloc[0];assert int(mm.sum())==z.sessions and abs(delta[mm].mean()-z.gain_kWh)<2.e-8
        assert np.allclose(x.groupby('dimension').contribution_to_total_kWh.sum().drop('prior_definition'),delta.mean(),atol=1.e-8)
        selected=h[(h.regime==reg)&(h.design_budget=='H_plus_0.015')&(h.reference=='H0735')].iloc[0]
        assert selected.cost_hi<.02 and selected.harm_lo>.18
        leaf=tree[(tree.regime==reg)&(tree.selection=='training_best')].set_index('reference')
        assert leaf.at['costmix','lo']>.48 and leaf.at['P0M','hi']<0
        audit.append(dict(regime=reg,vehicles=N,full_unmet=float(full.mean()),H_gain=float(delta.mean()),harm_vs_old4h=float((full-old>.1).mean())))
    assert sum(reg_total)==913792
    fi=pd.read_csv(p/'field_error_slices.csv');co=pd.read_csv(p/'field_direction_contribution.csv');sw=pd.read_csv(p/'field_direction_switch.csv')
    for base in ['Office1','Caltech','JPL']:
        sub=fi[(fi.site==base)&(fi.slice=='all')].set_index('model');sumdir=co[co.site==base].contribution_to_total_gain_A.sum()
        assert np.isclose(sumdir,sub.at['physical','session_MAE']-sub.at['treeRes','session_MAE'])
        if base=='JPL':assert sw[(sw.site==base)&(sw.policy=='physical_rise_treeRes_fall')].iloc[0].lo_vs_treeRes>0
    return {'verified':True,'simulation':audit,'vehicle_slice_rows':len(v),'component_slice_rows':len(m),'field_error_slice_rows':len(fi),'max_difference_from_published_panel_kWh':s.max_abs_panel_difference.max()}
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--project',required=True,type=Path);a.add_argument('--work',required=True,type=Path);a.add_argument('--out',required=True,type=Path);z=a.parse_args()
    out=validate(z.out,z.project,z.work);(z.out/'verification.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
