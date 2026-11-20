"""Summarize measured end-state differences and local serving throughput."""
import json
import numpy as np,pandas as pd
from scipy.stats import binomtest
from score import ci
from setup_kernel import ROOT
R=ROOT/'results'
def main():
    v=pd.read_csv(R/'visual_cases.csv');a=v.pivot(index='task',columns='route',values='verified').astype(int);winners=int(((a.api==1)&(a.ui==0)).sum());losers=int(((a.api==0)&(a.ui==1)).sum())
    summary={'matched_tasks':len(a),'api_only':winners,'ui_only':losers,'both_correct':int((a.api&a.ui).sum()),'both_incorrect':int(((1-a.api)&(1-a.ui)).sum()),'paired_ui_minus_api':ci(a.ui-a.api).tolist(),'mcnemar_exact_p':float(binomtest(winners,winners+losers,.5).pvalue) if winners+losers else 1.,'counts':a.sum().to_dict(),'median_seconds':v.groupby('route').seconds.median().to_dict(),'p95_seconds':v.groupby('route').seconds.quantile(.95).to_dict()}
    (R/'visual_pairs.json').write_text(json.dumps(summary,indent=2))
    z=pd.read_csv(R/'controlled_cpu_serving.csv');rows=[]
    ref=z[z.hot.eq(0)&z.con.eq(1)].set_index(['rep','shared','request']);idx=['rep','shared','request']
    for (shared,hot,con),d in z.groupby(['shared','hot','con']):
        b=d.groupby('rep').first();base=ref.reindex(pd.MultiIndex.from_frame(d[idx]))
        rows.append([shared,hot,con,len(d),d.cached_tokens.mean(),b.warmup_s.mean(),d.ttft_s.median(),d.ttft_s.quantile(.95),len(d)/b.group_seconds.sum(),len(d)/(b.group_seconds+b.warmup_s).sum(),d.correct.mean(),int((d.choice.to_numpy()!=base.choice.to_numpy()).sum()),np.max(abs(d.logit_difference.to_numpy()-base.logit_difference.to_numpy()))])
    pd.DataFrame(rows,columns='shared_prefix cache_warmed concurrency requests prefix_tokens warmup_s median_TTFT_s p95_TTFT_s warm_requests_s including_warmup_requests_s correct_rate choice_mismatches max_logit_delta'.split()).to_csv(R/'cpu_serving_summary.csv',index=False)
if __name__=='__main__':main()
