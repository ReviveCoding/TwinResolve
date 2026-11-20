"""Assemble the Korean execution report from numeric result tables and the frozen decisions."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from setup_kernel import ROOT
R=ROOT/'results'
def df(n):return pd.read_csv(R/(n+'.csv'))
def jj(n):return json.loads((R/(n+'.json')).read_text())
def val(x,n=4):return f'{x:.{n}f}'
def signed(x,n=4):return f'{x:+.{n}f}'.replace('-','−')
def span(x,l,u,n=4):return f'{val(x,n)} [{val(l,n)}, {val(u,n)}]'.replace('-','−')
def tab(h,rows):
    return '\n'.join(['| '+' | '.join(h)+' |','| '+' | '.join(['---']*len(h))+' |',*['| '+' | '.join(map(str,r))+' |' for r in rows]])
def rows(f,expr):return df(f).query(expr).copy()
def meanmetric(n,q,k):return float(rows(n,q)[k].mean())
def src(names):return '근거 표 파일은 '+', '.join('`'+n+'`' for n in names)+'이다.'
def report():
    sections=[]
    sections.append("""# TwinResolve 실제 실험 결과

최종 후보는 충전 제어의 강한 기준선인 v2보다 미충족량과 운영 요금을 모두 줄였다. 기준선을 바꾸면 개선 폭이 달라진다. 균등 공동 보정 대비 개선은 세션당 0.1139 kWh였고 v2 선택 정책 대비 개선은 0.0399 kWh였다. 세 기준선에 모두 요구했던 0.10 kWh에 도달하지 않아 기존 운영 정책을 교체하는 판정은 보류했다.

기본 제어의 16개 요인 셀과 후속 탐색 46·30·21·16개를 실행했다. 합계 129개는 단계별 설계 셀 수이며 반복 등장하는 기준선도 있다. 관측 예산과 차량별 감사까지 독립 생성한 미래 충전일은 118,784개다. 같은 날에 정책을 여러 번 평가해도 하루로 셌다.

아래 kWh·비용 효과는 실행한 제어 시뮬레이터의 측정값이다. 실제 충전소에서 얻은 출차·요청량·전류 예측 점수, 실제 참가자의 후속 설문, 실제 공개 가중치로 얻은 모델 출력과 구별한다. 사용자의 과거 프로젝트 성과를 이번 결과로 합산하지 않았다.

## 1. 최종 후보가 무엇을 바꾸었나

기존 v2의 사례별 관측과 수정 대상을 유지했다. 예측 필요 전력이 설비 전력의 55% 이상인 차량에서만 저가 시간대의 유효 체류시간을 0.40배, 중간 요금에는 0.94배, 고가에는 1.35배로 사용했다. 저가 구간에서는 계획을 앞당기고 고가 구간에서는 여유를 줬다. 2·4·6·8시간 계획창을 직접 비교한 결과 개발 자료에서 원래 4시간이 선택됐다. 실제 출차시각이나 배터리 상태를 알고 내린 결정은 없다.

독립 확증 128패널, 패널당 8개 사례와 사례당 12개 미래 충전일, 하루 8대의 비교다. 차이는 동일 패널에서 산출했고 95% 구간은 패널을 다시 뽑아 계산했다. 상대율의 분모는 각 기준선의 절대 부족량이다.""")
    h=rows('horizon',"locked and split=='confirm'")
    labels={'uniform':'균등 공동 보정','matched_joint':'같은 정보·예산의 공동 보정','v2_selective':'기존 v2 선택 정책','stage4_locked':'직전 단계의 가격 정책'}
    hdr=['기준선','기준선 → 최종 부족량, kWh/세션','감소량 [95% 구간]','상대 감소','추가 요금 [95% 구간], $/차량','제약 위반','0.10·비용 판정']
    out=[]
    for ref in ['uniform','matched_joint','v2_selective','stage4_locked']:
        r=h[h.reference.eq(ref)].iloc[0]
        out.append([labels[ref],f'{r.baseline_unmet:.4f} → {r.unmet:.4f}',span(r.gain,r.lo,r.hi),f'{r.pct:.3f}%',span(r.cost_add,r.cost_lo,r.cost_hi),int(r.violations),'통과' if r.pass_gate else '미달'])
    sections.append(tab(hdr,out))
    st=rows('horizon',"locked and split=='stress'").set_index('reference')
    sections.append(f"별도 반응곡선·수요 충격 스트레스에서 균등 대비 감소량은 {span(st.loc['uniform','gain'],st.loc['uniform','lo'],st.loc['uniform','hi'])} kWh였다. v2 대비로는 {span(st.loc['v2_selective','gain'],st.loc['v2_selective','lo'],st.loc['v2_selective','hi'])} kWh였다. 세 기준선의 공동 통과 기준을 유지했다.")
    sections.append(f"최종 후보의 0.5 kWh 이내 충족 비율은 v2 대비 {100*h[h.reference.eq('v2_selective')].iloc[0].met_fraction_change:+.3f}%p, 균등 공동 대비 {100*h[h.reference.eq('uniform')].iloc[0].met_fraction_change:+.3f}%p였다. 따라서 평균 부족량이 줄어도 v2보다 충족 차량 비율이 동시에 높아지지는 않았다.")
    sections.append("## 2. 첫 설계에서 최종안까지\n\n각 줄의 후보는 해당 단계의 개발 자료에서 정했다. 단계 간 절대 평균은 서로 다른 차량에서 구한 값이다. 같은 줄 안의 쌍 비교가 후보의 직접 효과다.")
    log=[]
    z=rows('policy_contrasts',"candidate=='portfolio' and split=='test'").set_index('baseline')
    log.append(['첫 선택기','16요인 조합 중 사례별 선택',signed(z.loc['v2_selective','gain']),signed(z.loc['uniform','gain']),signed(z.loc['uniform','cost_hi']),'v2보다 악화'])
    for n,label,what in [('reserve_grid','기한 여유','고필요전력만 0.72배'),('dispatch_grid','피크 동률','개발에서 v2로 복귀'),('continuity','요금·연속성','가격별 0.55/1.10/1.30'),('horizon','요금·계획 기간','가격별 0.40/0.94/1.35, 4시간')]:
        m=rows(n,"locked and split=='confirm'").set_index('reference');u=m.loc['uniform'];v=m.loc['v2_selective']
        log.append([label,what,signed(v.gain),signed(u.gain),signed(u.cost_hi),'균등 대비 통과' if u.pass_gate else '공통 기준 미달'])
    sections.append(tab(['단계','동결 후보','v2 대비 kWh 이득','균등 대비 kWh 이득','균등 대비 추가요금 구간 상한, $','판정'],log))
    sections.append("원래 v1의 보정 대상 선택 이득 0.0454 kWh [0.0246, 0.0672]와 기존 전이 실험의 0.0283 [0.0212, 0.0354]를 별도로 보존했다. 기존 전이 실험에서 반영 강도까지 일치시킨 효과는 0.0036 [−0.0014, 0.0089]였다. 이번 첫 확증의 같은 비교는 0.0023 [−0.0026, 0.0073]으로, 대상 선택만의 기여는 여전히 불확실했다.")
    sections.append("기한 여유 정책은 v2 대비 0.0639 kWh로 최종안보다 큰 평균 이득을 기록했지만 세션당 에너지를 더 공급하면서 균등 대비 차량당 요금이 $0.0250 늘었다. 최종안은 v2 대비 추가 요금까지 줄여 비용 조건이 중요한 상황에서 연구 후보로 남았다. 두 후보의 단일 수치를 서로 다른 시험일에서 얻었으므로 단계 간 우월성 검정으로 사용하지 않았다.")
    sections.append("## 3. 각 구성요소가 실제로 한 일\n\n다른 세 요인의 두 수준을 고르게 평균한 2×2×2×2 요인 효과다. 단위는 kWh/세션이고 양수는 부족량 감소다. 상호작용은 ±1 부호 대비로 계산했다. 2요인 상호작용은 해당 차이의 차의 절반이다. 이 항들을 더해서 최종 제어 개선을 계산하지 않는다.")
    f=rows('factorial',"split=='test'").set_index('component');eff=[]
    for k,l in [('q80','80번째 백분위수 대 중앙값'),('gate','고필요전력 사례에만 적용'),('paired','6개 원래 쌍 대 주변분포의 곱'),('prefix','최근 실측 전류로 효율 갱신'),('q80 x gate','상위분위수 × 선택 적용'),('q80 x prefix','상위분위수 × 최근 전류')]:
        z=f.loc[k];eff.append([l,span(z.gain,z.lo,z.hi),'＜0.001' if z.p_holm<.001 else f'{z.p_holm:.4f}'])
    sections.append(tab(['대조','평균 효과 [95% 구간]','Holm 보정 p'],eff))
    pol=rows('policy_contrasts',"split=='test'")
    extra=[]
    for a,b,title in [('v2_selective','matched_joint','기존 선택 대 동일 정보 공동 보정'),('matched_shrink_selective','matched_joint','보정 강도도 일치시킨 선택 효과'),('pulse_blind','uniform','펄스를 가하고 측정값을 가림'),('pulse_read','pulse_blind','같은 펄스에서 측정값만 추가 사용')]:
        t=pol[pol.candidate.eq(a)&pol.baseline.eq(b)].iloc[0];extra.append([title,span(t.gain,t.ci_lo,t.ci_hi)])
    sections.append(tab(['분리한 메커니즘','부족량 감소 [95% 구간], kWh/세션'],extra))
    acq=rows('acquisition_paired',"split=='confirmation' and budget==4").set_index('reference')
    sections.append("같은 관측 예산 4에서 1,697개 허용 조회 조합의 전수 열거는 탐욕 방식과 이득이 같았다. 개별 순위 대비 차이는 "+span(*acq.loc['independent',['enumeration_gain','lo','hi']])+" kWh, 기존 v2 대비 차이는 "+span(*acq.loc['prior_v2',['enumeration_gain','lo','hi']])+" kWh였다. 이는 제한된 훈련 기증 표본에서 만든 대리목적을 정확히 푼 실험이다. 조회가 여러 사례에 걸쳐 있을 때 계산량을 늘리는 것만으로 실제 목적이 개선되지 않았다.")
    sections.append("## 4. 누구의 에너지를 회수했고 어느 차량이 손해를 봤나")
    tail=df('final_vehicle_tails').pivot(index='metric',columns='reference',values='estimate')
    rt=[]
    for k,n,unit in [('gain','평균 순감소','kWh'),('recovered','더 공급받은 에너지의 전체 평균','kWh'),('displaced','덜 공급받은 에너지의 전체 평균','kWh'),('improved_share_over_0.1','0.1 kWh 초과 개선 차량','%'),('worsened_share_over_0.1','0.1 kWh 초과 악화 차량','%'),('worst_vehicle_gain','하루 최악 차량의 부족량 감소','kWh'),('within_panel_upper10pct_gain','패널 내 상위 10% 부족량 평균 감소','kWh')]:
        rt.append([n,unit,*[val(tail.loc[k,ref]*(100 if unit=='%' else 1),2 if unit=='%' else 4) for ref in ['uniform','matched_joint','v2_selective']]])
    sections.append(tab(['독립 감사 6,144 모의일','단위','균등 대비','동일 정보 공동 대비','v2 대비'],rt))
    sections.append(f"v2 대비 평균 회수 {tail.loc['recovered','v2_selective']:.4f}에서 이동 {tail.loc['displaced','v2_selective']:.4f}를 빼면 순이득 {tail.loc['gain','v2_selective']:.4f} kWh다. 0.1 kWh 넘게 악화된 차량의 비율도 함께 봐야 한다. 양 정책에 같은 미관측 수요를 적용해 0.8D~1.2D 전체 범위를 점검한 평균 이득의 범위는 {tail.loc['shared_demand_lower','v2_selective']:.4f}~{tail.loc['shared_demand_upper','v2_selective']:.4f} kWh다. 수요 구간은 민감도 가정이다.")
    hr=rows('headroom',"split=='test'").set_index('quantity')
    sections.append("최초 확증의 사례별 첫 미래일에서 균등 정책 대비 완화된 물리 상한의 여지는 "+span(*hr.loc['relaxed_feasible_useful_energy_minus_uniform',['estimate','lo','hi']])+" kWh/세션, 실제 출차와 수요를 미리 제공한 기존 제어기의 여지는 "+span(*hr.loc['perfect_forecast_policy_minus_uniform',['estimate','lo','hi']])+" kWh였다. 첫 수치는 제약 완화를 포함한 이론 상한이다. 두 번째는 미래정보를 준 특정 제어기의 성과로, 현실에서 확보 가능한 개선량의 보장은 아니다.")
    sections.append("## 5. 실제 시각·수요·전류에서의 검증\n\nNREL 원자료 40,979행에서 시점·신고·중복 조건을 적용해 10,760건을 사용했다. 그중 2021년 출차 예측은 1,781건이다. 아래 재생은 실제 연결·분리시각과 신고량이 있는 191일·1,310건으로 한정했다. 배선, 전류 한도 및 벌크 전력요금은 모의 조건이다. 비교군은 같은 현장 자료로 만든 균등 H 보정이며, 두 정책 모두 동일 자료를 사용했다.")
    fr=rows('field_replay',"method=='locked_tariff_stage5'");sections.append(tab(['수요 대리 목표','명령 지연','후보 부족량','균등 H 대비 감소 [95% 구간], kWh','추가 요금 [95% 구간], $'],[['신고량' if z.target=='reported' else '기록된 과거 공급량',f'{5*z.lag}분',val(z.unmet),span(z.gain,z.lo,z.hi),span(z.cost_add,z.cost_lo,z.cost_hi)] for z in fr.itertuples()]))
    sections.append("신고량 기준에서 지연 0분이면 비용은 줄지만 미충족량이 증가했다. 10분 지연 조건의 이득은 0을 가로질렀다. NREL에는 기존 선택기의 물리 조회 입력과 차량별 응답 지연 진실값이 없어서 기한 규칙만 공통 H에 연결했다. 이 결과는 전체 정책의 현장 인과효과를 식별하지 않는다.")
    j=df('joint_real_contrasts');sections.append("같은 주변분포를 썼을 때 조기 출차와 높은 신고량의 결합을 원래 쌍으로 보존하는 방법은 대표 사건(240분 미만·16 kWh 이상)에서 이득을 주지 못했다. 출차 시간대·요일 셀에서 Brier 이득은 Caltech −0.01720, JPL −0.00282, ACN에서 NREL로 이전했을 때 −0.00156, NREL 내부 시간 이전 −0.00121이었다. 후속 비교에서 개발 자료는 이 사건의 쌍 가중치를 0으로 정했다. JPL 2019년 가을 별도 기간의 직접 GBDT는 독립 주변분포보다 Brier를 0.0063 개선했지만 2020년 기간에는 구간이 0을 포함했다.")
    cur=rows('current_paired',"slice=='all' and model=='transition_gate'")
    ctx=rows('context_contrasts',"channels=='all' and training=='both'")
    sections.append(tab(['실측 과제·기준선','Caltech 이득 [95% 구간]','JPL 이득 [95% 구간]'],[[f'{t}분 전류 MAE 대 지속값, A',*[span(*cur[(cur.site==s)&(cur.horizon==t)].iloc[0][['gain_vs_persistence','lo','hi']]) for s in ['caltech','jpl']]] for t in [5,15,30]]+[[lab,*[span(*ctx[(ctx.site==s)&(ctx.baseline==base)].iloc[0][['MAE_gain','lo','hi']]) for s in ['caltech','jpl']]] for base,lab in [('charging_only_both','다채널 대 충전 단독, 도착 건/시간'),('all_more_supervision','결합 사전학습 대 같은 총 업데이트의 추가 지도'),('hour_week_profile','다채널 대 시간대 중앙값')]]))
    sections.append("사이트별 실제 시험은 2,940시간이다. 동결된 시계열 창에서 42개 모형을 독립 재학습해 사이트별 결과 84행과 대조 결과 84행을 같은 수치로 재현했다. 다채널 모델은 지역 전력수요·태양광·풍력·기상·프로젝트 요금표를 사용했다. Caltech의 충전 단독 대비 이득이 JPL에서는 손실로 바뀌었다. EIA는 48시간, 일별 날씨는 2일을 지연시켰다. 최종 수정본 아카이브라서 당시 최초 공개값의 완전 재생은 보장할 수 없다.")
    sections.append("## 6. 내부 물리 표현의 역할\n\n공식 ACN-Sim 배터리의 감쇠 시작점을 바꾸고 동일 외생 명령·잡음을 쓴 쌍을 생성했다. 3개 초기화의 Transformer를 동일하게 학습하고, 한 군에만 예측 개입 차이와 실제 쌍 차이의 제곱오차를 추가했다. SVD 방향은 훈련 쌍에서만 추정했다.")
    lp=rows('latent_physics',"subset=='all'");lc=df('latent_contrasts')
    proposals=['observable_ridge','sham','random4','rank1','rank4','full_donor'];names=['관측값 Ridge','위약 개입','무작위 4차원','학습 1차원','학습 4차원','전체 기증 상태']
    tr=[]
    for k,lab in zip(proposals,names):
        q=lc[(lc.effect_loss)&lc.intervention.eq(k)&lc.baseline.eq('observable_ridge')].iloc[0]
        tr.append([lab,val(lp[(~lp.effect_loss)&lp.intervention.eq(k)].effect_MAE_A.mean(),3),val(lp[(lp.effect_loss)&lp.intervention.eq(k)].effect_MAE_A.mean(),3),span(q.gain,q.lo,q.hi,3)])
    sections.append(tab(['물리 개입','일반 훈련 MAE, A','개입 손실 훈련 MAE, A','개입 손실군의 Ridge 대비 이득'],tr))
    sections.append("개입 손실의 4차원 표현은 1,536쌍에서 관측 Ridge 0.712 A를 약 0.445 A로 낮췄다. 전체 기증 상태 대비 이득은 −0.0007 A [−0.0015, 0.0001]로 우위를 입증하지 않았다. 이는 제한된 배터리 모형에서 개입 효과를 압축해 보존한 결과다. 실제 차량에서 저차원 물리 상태가 유일하게 식별된다는 뜻은 아니다.")
    return sections
def finish():
    sections=report()
    sections.append("## 7. 같은 사람의 미래 선택과 실제 운전자의 출차\n\n공개 설문의 같은 사람 재응답 6,174건과 NREL 신고 세션 10,760건은 각각 다른 과제다. 설문에는 이전 선택·보조 문항, EV에는 도착 시간대·신고 체류시간 범주·이전 조기 출차 빈도를 제공했다. 언어모델과 단순 로지스틱이 같은 정보로 겨루게 하고 각 과제의 강한 추가 기준선도 사용했다.")
    human=df('human_metrics');delta=df('human_paired');cohort=df('human_splits')
    cols=['데이터','적합 / 보정 / 시험','시험 묶음 수','고유 기본 입력','개발 혼합의 Qwen 가중치']
    domains={'public_retest':'동일 참가자 재응답','EV_NREL':'NREL 조기 출차'}
    sections.append(tab(cols,[[domains[r.domain],f'{r.train:,} / {r.cal:,} / {r.test:,}',r.test_clusters,r.distinct_test_prompts,f'{r.mix_weight:.2f}'] for r in cohort.itertuples()]))
    names={'population':'훈련 모집단 평균','matched_logistic':'같은 입력의 로지스틱','repeat_previous':'같은 문항의 이전 응답 반복','numeric_rich_logistic':'연속 수치까지 쓴 로지스틱','qwen_order_avg':'동결 Qwen·순서 평균','qwen_platt':'Qwen·확률 보정','qwen_stat_mix':'Qwen·통계 혼합','output_LoRA_random':'출력 두 행 LoRA·무작위','output_LoRA_error':'출력 두 행 LoRA·고오류','output_LoRA_value':'출력 두 행 LoRA·가치 우선'}
    hm=[]
    for r in human.itertuples():
        if r.model not in names:continue
        x=delta[delta.domain.eq(r.domain)&delta.model.eq(r.model)].iloc[0]
        hm.append([domains[r.domain],names[r.model],f'{100*r.accuracy:.1f}%',f'{r.brier:.4f}',span(x.brier_gain,x.lo,x.hi)])
    sections.append(tab(['과제','모형','정확도','Brier ↓','동일 입력 로지스틱 대비 Brier 이득 [95% 구간]'],hm))
    for domain in domains:
        m=human[human.domain.eq(domain)].set_index('model');best=m.brier.idxmin();mix=delta[delta.domain.eq(domain)&delta.model.eq('qwen_stat_mix')].iloc[0];label=names.get(best,best)
        sections.append(f"{domains[domain]}에서 시험 Brier가 가장 낮았던 기술적 비교 행은 {label}({m.loc[best,'brier']:.4f})다. 보정 자료에서 가중치를 정한 혼합의 동일 입력 로지스틱 대비 이득은 {span(mix.brier_gain,mix.lo,mix.hi)}이었다. 이 과제의 선택지 순서를 바꿨을 때 동결 Qwen의 Brier는 {m.loc['qwen_raw_AB','brier']:.4f}에서 {m.loc['qwen_raw_BA','brier']:.4f}로 변했다.")
    sx=rows('human_strong_contrasts',"domain=='EV_NREL' and candidate=='qwen_stat_mix' and comparator=='numeric_rich_logistic'").iloc[0]
    sy=rows('human_strong_contrasts',"domain=='public_retest' and candidate=='matched_logistic' and comparator=='repeat_previous'").iloc[0]
    sections.append("NREL의 Qwen 혼합을 수치형 강한 기준선에 직접 비교한 Brier 이득은 "+span(sx.brier_gain,sx.lo,sx.hi)+"였다. 같은 참가자 설문에서 로지스틱과 이전 답을 그대로 반복하는 방법은 정확도가 같았지만, 로지스틱의 Brier 이득은 "+span(sy.brier_gain,sy.lo,sy.hi)+"였다. 이전 응답에 확률 1을 부여하면 응답을 바꾼 참가자의 예측 손실이 커진다.")
    sections.append("각 도메인의 두 출력 행 LoRA는 3개 커리큘럼×3시드로 적합했다. 전체 차원 2,560의 마지막 은닉값과 두 선택지 로짓, 나머지 어휘의 합을 사용했다. 매번 같은 짧은 입력 조합을 재사용했으므로 훈련 토큰 수를 새로운 사람이나 서로 다른 질문 수로 해석할 수 없다.")
    sections.append("## 8. 도구 프로그램 선택, 자유 생성, 화면 조작")
    full=df('full_sft');old=df('tool_workflows');base=old.query("split=='test' and class_name=='all' and policy=='frozen'").iloc[0]
    sections.append(f"선택지형 도구 과제에서 동결 Qwen3-4B는 24개 중 {int(base.passed)}개를 통과했다. 전체 어휘의 출력 투영을 학습한 값은 다음과 같다. 세 커리큘럼 모두 시드별 비패딩 524,288토큰, 128회 업데이트, 같은 프롬프트 길이와 지도 답변 수로 맞췄다. 32개 학습·12개 개발·24개 시험은 '예산 확인, 센서 조회, 수리, 감사 제안' 네 유형으로 분리된 과제다. 개발·시험의 지시문 표현은 학습과 다르다. 시험 24건에는 고유 선택지형 프롬프트 16개가 있다.")
    fl=[]
    for k,g in full.groupby('curriculum'):
        fl.append([{'random':'무작위','error':'고오류','value':'가치 우선'}[k],len(g),f"{g.answer_tokens.min():,}~{g.answer_tokens.max():,}",f'{100*g.cal_pass.mean():.1f}%',f'{100*g.test_pass.mean():.1f}%',val(g.test_Brier.mean()),f"{g.numerical_rank.min()}~{g.numerical_rank.max()}"])
    sections.append(tab(['전체 어휘 LoRA','시드','시드별 지도 답변 토큰','개발 통과율','시험 통과율','시험 Brier 평균','수치적 랭크'],fl))
    fs=jj('full_sft_audit');op=jj('open_tool_summary')
    sections.append(f"전체 어휘 151,936개의 출력 투영에 rank 16 어댑터 {fs['parameters']:,}개 매개변수를 적합했다. 마지막 은닉값에서 복원한 나머지 어휘 log-sum-exp의 최대 차이는 {fs['other_logsumexp_max_error']:.2g}였다. 최대 특잇값의 0.01% 기준 수치적 랭크는 {int(full.numerical_rank.median())}였다. 가치 우선과 개발에서 선정된 무작위 대조의 시험 통과율 차이는 0%p였다. 두 답변 행만 학습한 9개 대조도 같은 통과율을 기록했다. 전체 Transformer의 attention/MLP 가중치 미세조정은 별개다.")
    revision=jj('revised_sft_audit');initial_overlap=df('curriculum_overlap');revised=df('revised_sft_training');confirm=df('revised_sft_confirmation')
    ri=revised.groupby('curriculum').mean(numeric_only=True);cf=confirm.groupby('curriculum').mean(numeric_only=True)
    sections.append("### 같은 데이터를 받은 가치 우선군을 다시 설계한 결과")
    sections.append(f"초기 전체 어휘 실험에서 무작위와 가치 우선의 학습 사례가 같은 위치에서 일치한 비율은 {initial_overlap.query("curriculum=='value'").identical_sample_position_vs_random.mean():.1%}였다. 질문 길이별로 답변 수를 정확히 맞추자 우선순위를 바꿀 여지가 사라졌다. 따라서 초기 시험의 0%p는 가치 우선 학습 효과를 식별하지 못한다.")
    sections.append(f"수정안은 매 업데이트의 총 4,096토큰과 답변 수를 유지하고 합계 길이가 같은 세 사례를 묶어 교체했다. 새 가치 우선군과 무작위군의 훈련 프롬프트 분포 차이(TV)는 평균 {ri.loc['value','prompt_TV']:.3f}, 평균 과제 가치는 {ri.loc['random','mean_priority']:.3f}에서 {ri.loc['value','mean_priority']:.3f}로 바뀌었다. 기존 시험의 문항 표현을 재사용하지 않은 새 32개 과제를 생성해 고정했다. 무작위·고오류 중 대조군은 기존 개발 과제만으로 선택했다.")
    sections.append(tab(['새 유보 과제','평균 통과율','평균 Brier','새 프롬프트 수'],[[{'random':'무작위','error':'고오류','value':'가치 우선','frozen':'동결 Qwen'}[k],f"{x.pass_rate:.1%}",f"{x.Brier:.4f}",32] for k,x in cf.iterrows()]))
    sections.append("새 가치 우선군의 개발 선정 대조 대비 유보 통과율 차이는 "+span(*(np.array(revision['gain_vs_dev_control'])*100),1)+"%p였다. 이 비교는 실제로 다른 과제 분포를 학습했다. 32개 문항은 한 로컬 도구 문법의 변형이므로 다른 업무의 일반화에는 추가 자료가 필요하다.")
    sections.append(f"선택지를 없애고 JSON 도구 계획을 직접 생성하게 하면 같은 유형의 24개 과제 중 {op['passes']}개가 독립 실행기의 최종 상태 검증을 통과했다. 결정적 정답 프로그램은 {op['scripted_passes']}/24였다. 독립 이항표본으로 가정한 단일 성공률의 95% 정확 구간은 {100*op['binomial_exact_95'][0]:.1f}~{100*op['binomial_exact_95'][1]:.1f}%다. 네 가지 고정 과제 유형에 한정한 결과다. 생성 결과에서 JSON으로 읽힌 건수는 {op['valid_json']}/24였고 산출 토큰은 총 {op['outputs_tokens']:,}개였다. 주된 판정별 횟수는 "+', '.join(f'{k} {v}건' for k,v in op['failure_counts'].items())+"이다. 이 결과는 한 번 생성한 계획을 로컬에서 실행한 기록이다.")
    vision=jj('visual_pairs');vs=df('visual_summary')
    vr=[]
    for t in vs.type.unique():
        d=vs[vs.type.eq(t)].set_index('route');vr.append([t,int(d.loc['api','tasks']),f"{d.loc['api','state_match']:.1%}",f"{d.loc['ui','state_match']:.1%}"])
    sections.append(tab(['화면·API 과제','짝 수','구조화 입력 상태 일치','화면 입력 상태 일치'],vr))
    sections.append(f"동일 Qwen3-VL-2B가 구조화된 상태로 {vision['counts']['api']}/48, 실제 렌더링된 픽셀로 {vision['counts']['ui']}/48에 성공했다. 화면만 성공 {vision['ui_only']}건, 구조화 입력만 성공 {vision['api_only']}건, 화면−구조화 짝 차이 {span(*(np.array(vision['paired_ui_minus_api'])*100),1)}%p다. 짝 불일치에 대한 정확 McNemar p값은 {vision['mcnemar_exact_p']:.3f}였다. 단일 요청 중앙 시간은 각각 구조화 {vision['median_seconds']['api']:.2f}초, 화면 {vision['median_seconds']['ui']:.2f}초였다. 사용한 화면은 네 종류의 2행 과제이고, 정해진 행에서 버튼 안 클릭 좌표를 계산했다.")
    sections.append("## 9. 실제 서빙 측정, 데이터 품질, 공개 집계")
    su=df('cpu_serving_summary');sections.append(tab(['공유 접두어','캐시 사전 입력','동시 요청','중앙 TTFT, 초','처리량, 요청/초','예열 포함 처리량','직렬 냉시작과 선택 불일치'],[[int(r.shared_prefix),int(r.cache_warmed),int(r.concurrency),val(r.median_TTFT_s,3),val(r.warm_requests_s,3),val(r.including_warmup_requests_s,3),r.choice_mismatches] for r in su.itertuples()]))
    control=su[su.shared_prefix.eq(1)].set_index(['cache_warmed','concurrency'])
    cold=control.loc[(0,1),:];hot=control.loc[(1,1),:];batch=control.loc[(0,4),:]
    sections.append(f"공유 접두어 입력의 직렬 처리량은 냉시작 {cold.warm_requests_s:.3f}에서 캐시 예열 후 {hot.warm_requests_s:.3f} 요청/초였다. 예열 비용을 포함하면 {hot.including_warmup_requests_s:.3f} 요청/초다. 같은 냉시작에서 동시 요청 4개의 처리량은 {batch.warm_requests_s:.3f} 요청/초였다. 직렬 냉시작과 전체 실험의 선택지 불일치는 {int(su.choice_mismatches.sum())}건이었다.")
    sections.append("이 측정은 Qwen3-4B Q4_K_M과 동일한 CPU llama.cpp 엔진에서 한 토큰을 내는 작업이다. 모든 조합에서 동일한 공유 KV 버퍼를 사용했다. 별도 버퍼에서 접두어 복사가 중단된 초기 실행은 제외하고 전체 조합을 다시 계산했다. 요청 4개, 조합당 순서가 무작위화된 2회로 표본이 작다. 별도 기록한 8개 프롬프트의 초기 접두어 측정은 스레드 수도 달라 부가 자료로만 보존했다. 현재 실행 호스트에는 CUDA GPU가 없고 연결 가능한 RTX 4090에서는 다른 연구 연산이 진행 중이었다. 해당 GPU의 전용 Transformers/vLLM 처리량·VRAM·손익분기 또는 클라우드 비용 수치는 산출하지 않았다.")
    q=jj('asof_audit');pr=df('ev_privacy').groupby('method').mean(numeric_only=True).TV;delay=rows('ev_reporting_delay',"routing=='asof_fallback'").set_index('feed_delay_min')
    sections.append(f"NREL {q['real_sessions']:,}세션의 시점 이벤트 {q['input_events']:,}개를 재전송·재시작한 후 중복 행은 {q['duplicate_rows']}개였다. 시험 스냅숏 {q['heldout_snapshots']:,}개의 미래에 도착하는 수정값을 바꿨을 때 과거 입력의 변화는 {q['future_revision_changes']}건이었다. 신고 수신 지연을 0분에서 15분으로 주입하면 적시 입력 비율이 {delay.loc[0,'available_rate']:.1%}에서 {delay.loc[15,'available_rate']:.1%}로, 시간 정보만 사용한 기준 대비 Brier 이득은 {delay.loc[0,'gain_clock']:.4f}에서 {delay.loc[15,'gain_clock']:.4f}로 바뀌었다. 실제 지연을 역추정한 값은 아니다.")
    sections.append(f"이용자별 최대 8세션으로 제한한 48칸 집계에서 향후 관측 분포 대비 총변동거리(TV)는 원본 {pr['raw']:.3f}, 기여 제한만 적용 {pr['clip8']:.3f}, 제한과 Laplace 잡음 적용 시 ε=1에서 {pr['eps1']:.3f}, ε=4에서 {pr['eps4']:.3f}, ε=8에서 {pr['eps8']:.3f}였다. 잡음군은 64개 난수의 평균이며 추가/제거 이웃관계에서 단일 히스토그램 민감도는 8이다. 원본과 효용 수치를 포함한 이 보고서 전체에 차등 프라이버시 보장을 부여하지 않는다.")
    sections.append("""## 10. 재현과 채택 결정

기존 v1 제어기 결과 3개 표를 기존 은행에서 다시 계산했다. 새 독립 실행으로 기존 연구 전이 패키지의 76개 해시와 결과표 15개·감사기록 2개를 재현했다. 추가로 원래 T1~T5, D1~D6의 CSV를 원자료와 기존 은행에서 다시 계산했다. 비교한 14개 표의 수치가 일치했고 D5의 CPU 시간 항목만 장비 부하에 따라 달랐다. 새 실행 패키지는 새 선택기를 다시 적합하고 4개 후속 탐색 전체의 95% 구간·비용·판정까지 배열에서 독립 재계산하는 명령을 포함한다.

| 결정 | 판단 근거 |
|---|---|
| 기존 v2를 운영 기준으로 유지 | 최종 후보가 독립 모의 시험에서 v2 대비 에너지·요금 양쪽을 개선했지만 세션당 0.10 kWh에 미달했다. 현장 시각 재생에서도 지연 가정에 따라 결과 부호가 바뀌었다. |
| 요금대별 기한 규칙은 후속 후보로 보존 | 균등 공동 보정 대비 독립 확증과 스트레스에서 모두 사전 기준을 넘었다. 차량별 평균 이득과 손해 비율을 함께 기록했다. |
| 개입 손실이 있는 4차원 물리 표현을 진단 모듈에 채택 | 같은 배터리 개입 조건에서 강한 Ridge보다 오차가 작고 전체 기증 상태와 비슷했다. 전류 예측이나 실제 충전량 개선으로 전이됐다는 근거는 별도다. |
| 실측 행동의 기본 비교에 동일 입력 통계모델을 유지 | 관측된 두 모집단에서 Qwen의 선택 순서·확률 보정·개인 이력 대조를 거쳤다. 사이트별 효과와 과제별 최선 모형을 독립적으로 제시했다. |
| 가치 우선 도구 미세조정은 보류 | 학습 자료 분포의 차이를 확인한 새 32개 과제에서 동결 75.0%, 무작위 62.5%, 가치 우선 56.25%였다. 반면 동결 모델의 별도 자유 생성기는 로컬 상태 검증 24개를 모두 통과했다. |
| 비싼 관측 전수 탐색, 모든 사이트에 일괄 투입하는 다채널 예측기는 보류 | 실제 목적의 전수 탐색 우위가 없었고, 다채널 전이는 JPL에서 충전 단독 기준보다 악화됐다. |

현장 효과를 가장 잘 구분할 추가 자료는 차량별 파일럿 변경과 실제 전류가 함께 기록된 NREL 유사 사이트의 시간 로그다. 같은 출차·요청 조건에서 지연을 측정한 뒤 고정 정책을 평가해야 0분·10분 가정의 결과 차이를 해소할 수 있다. 다음 증거로는 독립 사이트의 사전 동결 비교, 충전 운전자와 연결된 실제 인터뷰, 전용 GPU의 추론 엔진 비교가 남는다.

데이터 원문 [ACN-Data](https://ev.caltech.edu/dataset.html) · [NREL 기술 보고서](https://www.govinfo.gov/content/pkg/GOVPUB-E9-PURL-gpo184523/pdf/GOVPUB-E9-PURL-gpo184523.pdf) · [Twin-2K-500](https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500) · [EIA](https://www.eia.gov/electricity/gridmonitor/) · [NOAA GSOD](https://www.ncei.noaa.gov/products/land-based-station/global-summary-of-the-day)

패키지의 results 폴더에는 표 전체와 미채택 후보, locks 폴더에는 단계별 설계와 개발 선택, inputs 폴더에는 동결 배열과 모델 출처가 있다. 결과표는 운영자가 조회하기 쉽게 별도 Excel에도 담았다.""")
    (ROOT/'deliver/TwinResolve_Executed_Results_KO.md').write_text('\n\n'.join(sections)+'\n')
if __name__=='__main__':finish()
