"""Select the highest-information tables for the workbook; full tables remain in the ZIP."""
import json,sys
import numpy as np,pandas as pd
from setup_kernel import ROOT
R=ROOT/'results'
def read(k):return pd.read_csv(R/(k+'.csv'),keep_default_na=False)
def main():
    blocks=[]
    def sheet(name,title,source,d):
        blocks.append(dict(name=name,title=title,source=source,columns=list(d.columns),rows=d.astype(object).where(pd.notna(d),None).values.tolist()))
    initial=read('policy_contrasts').query("split=='test' and candidate=='portfolio'").copy();absolute=read('policy_absolute').query("split=='test'").set_index('arm');records=[]
    for r in initial.itertuples():
        records.append(['1 최초 선택기',r.baseline,absolute.at[r.baseline,'unmet'],absolute.at['portfolio','unmet'],r.gain,r.ci_lo,r.ci_hi,r.relative_pct/100,r.cost_add,r.cost_hi,r.violations])
    for i,file in enumerate(['reserve_grid','dispatch_grid','continuity','horizon']):
        v=read(file)
        for r in v[v.locked & v.split.eq('confirm')].itertuples():
            records.append([['2 출차 여유','3 피크 동률','4 요금·연속성','5 최종 후보'][i],r.reference,r.baseline_unmet,r.unmet,r.gain,r.lo,r.hi,r.pct/100,r.cost_add,r.cost_hi,r.violations])
    sheet('정책 판정','독립 확증에서 세션당 부족량을 얼마나 줄였나','policy_contrasts, policy_absolute, reserve_grid, dispatch_grid, continuity, horizon',pd.DataFrame(records,columns=['단계','기준선','기준 부족 kWh','후보 부족 kWh','개선 kWh','개선 95% 하한','개선 95% 상한','상대 감소율','차량당 추가 $','추가 $ 상한','제약 위반']))
    for n,t,source,subset in [
      ('구성요소','같은 미래에서 2×2×2×2 요인과 상호작용','factorial',lambda d:d),
      ('차량별 효과','최종 정책의 회수·이동 및 상위 10% 차량 부족량','final_vehicle_tails',lambda d:d),
      ('현장 재생','NREL의 실제 시각에서 9개 규칙의 모의 운영 결과','field_replay',lambda d:d),
      ('실측 전류','실제 전류의 지속값 대비 MAE 감소량, A','current_paired',lambda d:d[d.slice.eq('all')]),
      ('지역 도착','다채널 사전학습의 사이트별 도착 MAE 감소량','context_contrasts',lambda d:d[d.training.eq('both')]),
      ('배터리 개입','개입 효과 예측 MAE 감소량, A','latent_contrasts',lambda d:d[d.baseline.eq('observable_ridge')]),
      ('관측 예산','전수 열거와 대리 최적화 기준선의 차이','acquisition_paired',lambda d:d),
      ('사람·출차','실제 동일 참가자와 NREL에서의 예측','human_metrics',lambda d:d),
      ('도구 학습','전체 어휘 LoRA 시드별 통과율과 Brier','full_sft',lambda d:d),
      ('도구 재검증','동일 토큰·답변 수에서 과제분포를 실제로 변화시킨 신규 유보 시험','revised_sft_confirmation',lambda d:d),
      ('생성 실행','자유 생성 계획의 독립 로컬 상태 판정','open_tool_cases',lambda d:d.drop(columns=['generated_plan','index'])),
      ('화면·API','실제 Qwen-VL 경로별 최종 상태 일치율','visual_summary',lambda d:d),
      ('CPU 서빙','동일 가중치·4스레드의 요청 처리량과 지연','cpu_serving_summary',lambda d:d),
      ('적시 신고','모의 수신 지연에 따른 실제 출차 예측 손실','ev_reporting_delay',lambda d:d[d.routing.eq('asof_fallback')]),
    ]:
      sheet(n,t,source+'.csv',subset(read(source)))
    (ROOT/'cache/book_rows.json').write_text(json.dumps(blocks,ensure_ascii=False,allow_nan=False))
if __name__=='__main__':main()
