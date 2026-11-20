"""Create the standalone Korean report from the diagnostic output tables."""
import csv, html, json, subprocess
from pathlib import Path
import pandas as pd
import numpy as np
here=Path(__file__).resolve().parent
tables={p.stem:pd.read_csv(p) for p in sorted((here/'tables').glob('*.csv'))}
parts=[]
def txt(s):parts.append('<p>'+s+'</p>')
def sec(n,s):parts.append(f'<h2 id="s{n}">{s}</h2>')
def title(s):parts.append('<h3>'+s+'</h3>')
def tab(cols,rows):
    parts.append('<div class="sc"><table><thead><tr>'+''.join('<th>'+html.escape(str(c))+'</th>' for c in cols)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(c))+'</td>' for c in row)+'</tr>' for row in rows)+'</tbody></table></div>')
def box(s):parts.append('<aside>'+s+'</aside>')
def fmt(x,n=3):return f'{x:,.{n}f}'
def p100(x):return f'{100*x:.1f}%'
def runs(name,**args):
    f=tables[name]
    for k,v in args.items():f=f[f[k]==v]
    return f
def one(name,**args):
    z=runs(name,**args);assert len(z)==1, (name,args,len(z));return z.iloc[0]
ko={'confirmation':'일반','stress':'스트레스','base':'기존 혼합','matched_sllf':'예산 조정 sLLF','plain_sllf':'표준 제약형 sLLF','caltech':'Caltech','jpl':'JPL','Boulder':'Boulder','NREL':'NREL'}
ss=['confirmation','stress'];rr=['base','matched_sllf','plain_sllf'];sites=['NREL','caltech','jpl','Boulder']
def two(v):return [ko[k] for k in v]
def forest(rows):
    left,right=150,615; low,high=-1.15,1.25;tr=lambda v:left+(v-low)*(right-left)/(high-low)
    sh=60+len(rows)*35
    svg=[f'<svg role="img" aria-label="사이트별 차량당 충전 부족량 감소와 주 단위 95% 구간" viewBox="0 0 720 {sh}" xmlns="http://www.w3.org/2000/svg"><title>반응 지연에 따른 사이트별 개선량</title>']
    for v in [-1,-.5,0,.5,1]:
        x=tr(v);svg.append(f'<path d="M{x},10 v{sh-42}" stroke="{("#52606d" if v==0 else "#e0e5e9")}"/><text x="{x}" y="{sh-9}" text-anchor="middle" fill="#46525e" font-size="12">{v:.1f}</text>')
    for i,(name,value,l,u,mode) in enumerate(rows):
        y=24+i*35;c='#07695b' if mode else '#99511a'
        svg.append(f'<text x="3" y="{y+4}" font-size="13" fill="#25333c">{name}</text><path d="M{tr(l)},{y} H{tr(u)}" stroke="{c}" stroke-width="3"/><circle cx="{tr(value)}" cy="{y}" r="5" fill="{c}"/><text x="630" y="{y+4}" font-size="13">{value:+.3f}</text>')
    svg.append('</svg>');parts.append('<figure>'+''.join(svg)+'<figcaption>기존 혼합 대비 부족량 감소(kWh/차량). 오른쪽은 개선, 왼쪽은 악화다. 구간은 동일 사이트 내 주 단위 짝 부트스트랩이다.</figcaption></figure>')
sec(1,'전체 성능과 운전자별 손익')
txt('평가 단위는 차량 한 대의 충전 세션이다. 부족량은 목표로 삼은 에너지에서 공급량을 뺀 값의 양수 부분이다. 아래의 이득은 기준선 부족량에서 후보 부족량을 뺀 값이므로 양수가 개선이다. 모든 정책은 동일한 날과 차량을 공유한다. 일반 48패널·1,536일·12,288세션, 스트레스 40패널·1,280일·10,240세션을 평가했다.')
rows=[]
for r in rr:
 for s in ss:
    a=one('distribution',cohort=s,ref=r);k=one('policy_contrasts',cohort=s,ref=r,metric='cost')
    v=one('service_transitions',cohort=s,ref=r,tolerance_kWh=.5)
    rows.append([ko[r],ko[s],f'{a.base:.3f} → {a.candidate:.3f}',f'{a.mean_gain:+.3f} [{a.ci_low:+.3f}, {a.ci_high:+.3f}]',f'{v.net_pp:+.2f}',f'{k.delta*100:+.2f}'])
tab(['기준선','환경','평균 부족량 kWh','평균 이득 [95% 구간]','목표 충족률 변화(%p)','추가비용(센트/차량)'],rows)
txt('기존 혼합은 4·6시간 계획과 사례별 보정을 사전에 정한 비율로 선택한다. 표준 제약형 sLLF는 잔여 요구량과 출차까지의 여유로 우선순위를 계속 갱신한다. 예산 조정 sLLF는 개발 차량군에서 요금대별 전류 한도를 조정해 비용 수준을 가깝게 맞춘 정책이다. 유보 자료에서는 후보가 예산 조정 sLLF보다 차량당 약 2센트를 더 사용했다. 모의 전력비에는 제시된 요금 가정을 적용했다.')
rows=[]
for s in ss:
 a=one('distribution',cohort=s,ref='base'); h=one('gain_thresholds',cohort=s,ref='base',kWh=.1); st=one('stability',cohort=s,ref='base')
 rows.append([ko[s],p100(h.helped),p100(h.unchanged_band),p100(h.harmed),f'{a.q05:+.2f} / {a["median"]:.2f} / {a.q95:+.2f}',f'{a.mean_positive_kWh:.3f} − {a.mean_negative_kWh:.3f}',f'{int(st.positive)}/{int(st.clusters)}'])
tab(['기존 혼합 대비','0.1 kWh 초과 이득','±0.1 kWh 이내','0.1 kWh 초과 손해','차량별 이득 P5 / P50 / P95','총이득 − 총손실¹','순이득 양수 패널'],rows)
txt('¹ 모든 차량을 분모로 계산했다. 일반은 0.535−0.327=0.207, 스트레스는 0.494−0.250=0.244 kWh다(표시값 반올림). 차량별 중앙값은 양쪽 모두 0이다. 극단 양쪽 5% 경계 밖을 제외해도 평균은 +0.128, +0.168 kWh였고, 한 패널씩 제외한 전체 평균은 +0.204~+0.213, +0.238~+0.249 kWh였다. 일반에서 예산 조정 sLLF 대비 이득은 전체 −0.040에서 양끝을 제외하면 +0.109로 바뀐다. 고객 손실을 평가할 때는 제거 전 수치를 사용했다.')
txt('별도 운영 보호 지표는 같은 차량이 4시간 v2에서 받았을 충전량과 비교한다. 사례당 32대에서 손실이 큰 4대의 평균은 기존 혼합 대비 +0.783, +0.741 kWh 악화됐다. 4시간 v2보다 0.1 kWh 넘게 손해를 본 차량 비율도 27.06%, 22.99%로 기존 허용 범위인 18%를 넘었다. 표 위의 24.62%, 19.73%는 기존 혼합과 직접 짝지은 차량별 손해율이어서 분모는 같아도 기준 정책이 다르다.')
sec(2,'개선이 발생한 차량과 악화된 차량')
txt('서로 겹치지 않는 세 집단으로 나눠 순이득의 합을 복원했다. 예상 체류시간과 연결 차량 수는 도착 시점 정보다. 기여율은 집단의 순이득 합계를 전체 순이득으로 나눈 값이다. 음수는 다른 집단의 이득을 상쇄한 정도다.')
rows=[]
for g,nm in [('early_low_traffic','10시 전 · 다른 연결 차량 0~1대'),('evening_short','16~21시 · 예상 체류 4시간 미만'),('others','나머지 차량')]:
 a,b=[one('driver_attribution',cohort=s,ref='base',partition='triage',level=g) for s in ss]
 rows.append([nm,f'{int(a.n):,} / {int(b.n):,}',f'{a.gain:+.3f} / {b.gain:+.3f}',f'{a.fraction_of_net*100:+.1f}% / {b.fraction_of_net*100:+.1f}%'])
tab(['도착 시 집단','일반 / 스트레스 세션','일반 / 스트레스 이득(kWh)','일반 / 스트레스 순기여율'],rows)
txt('별도 집단인 예상 수요 12 kWh 미만·예상 체류 8시간 이상 차량은 905건과 693건이었다. 예산 조정 sLLF 대비 부족량은 일반 2.414→1.347 kWh(44.2%), 스트레스 2.209→1.370 kWh(38.0%)였다. 기존 혼합 대비로는 14.5%, 13.8%다. 이 집단은 전체의 약 7%이고, 기존 혼합 대비 절대 개선은 나머지 차량과 유의하게 다르지 않았다. 공개 이력에서 같은 집단·표집 지연·예산 조정 sLLF를 쓰면 NREL 33건은 +0.717, Boulder 180건은 −0.180 kWh였다.')
txt('도착시간·예상 수요·예상 체류·혼잡도에 대해 모든 단일 및 두 변수 조합을 계산했다. 각 환경·기준선에서 양쪽 집단 모두 5% 이상이고 각각 12패널 이상에 나타난 54개 대비를 사용했다. 2개 환경과 3개 기준선에 걸친 324개 집단 대 나머지 차이 검정 중 179개가 Holm 보정 5%를 통과했다. 중첩 집단을 반복 검사하므로 179개를 독립적인 발견 수로 볼 수 없다. 이전에 개발 표본에서 선택한 세 집단의 효과와 204개 검정은 원래 분석표로 별도 보존했다.')
txt('일반에서 스트레스로 갈 때 기존 혼합 대비 이득은 +0.0366 kWh 커졌다. 위 세 집단의 비중 변화가 −0.0015, 같은 집단 안에서의 효과 변화가 +0.0381 kWh였다. 두 항은 평균을 정확히 복원하는 대칭 가중 분해다. 이런 분해만으로 집단 내부 변화의 원인을 식별할 수는 없다.')
sec(3,'같은 차량이 목표 충족선의 어느 쪽으로 이동했나')
rows=[]
for s in ss:
 for r in rr:
    a=one('service_transitions',cohort=s,ref=r,tolerance_kWh=.5)
    rows.append([ko[s],ko[r],f'{int(a.newly_served):,}',f'{int(a.lost_service):,}',f'{int(a.newly_served-a.lost_service):,}',f'{a.net_pp:+.2f} [{a.low_pp:+.2f}, {a.high_pp:+.2f}]'])
tab(['환경','기준선','새로 충족한 차량','충족을 잃은 차량','순증 차량','충족률 변화(%p), 95% 구간'],rows)
txt('목표 충족은 부족량 0.5 kWh 이하다. 예산 조정 sLLF 대비 순증은 일반 521대, 스트레스 554대다. 허용 부족량을 0.1, 0.5, 1, 2, 5 kWh로 바꿔도 순충족률은 각각 +3.99~+5.73%p, +3.72~+5.84%p였다. 추가 모의 비용을 순증 목표 충족 건수로 나누면 일반 0.50달러, 스트레스 0.35달러다. 이 값은 목표 달성 한 건에 가치를 부여하는 운영자가 쓸 수 있는 비용 비교다.')
txt('13개 정책의 평균값으로 파레토 경계를 계산했다. 일반 환경에서는 예산 조정 sLLF가 후보보다 평균 부족량과 비용 모두 작았다. 비용·부족량·충족률·꼬리손실을 동시에 보면 일반과 스트레스 모두 후보를 네 지표 전체에서 앞서는 정책은 없었다. 정책 순위는 표본 평균 및 열거한 13개 후보에 대한 결과이며 각 점의 순위 차이에 대한 동시 검정은 수행하지 않았다.')
sec(4,'충전기 반응 지연과 사이트별 재현성')
txt('NREL 1,310건, Caltech 954건, JPL 726건, Boulder 22,993건의 동일 세션을 두 지연 조건에서 다시 비교했다. 세션 수 합계는 25,983건이다. 첫 세 사이트의 목표는 신고한 수요이고 Boulder의 목표는 과거 공급량 대리값이다. 새로운 제어 정책이 공급하는 양과 비용은 물리 모형이 계산했다.')
rows=[]
for site in sites:
 for lag,nm in [('sampled_capped','표집'),('ten_min','10분')]:
    h=one('distribution',cohort=site+'_'+lag,ref='base');rows.append([ko[site]+' · '+nm,h.mean_gain,h.ci_low,h.ci_high,lag=='sampled_capped'])
forest(rows)
rows=[]
for site in sites:
 d=one('delay_sensitivity',site=site,ref='base');m=one('delay_sensitivity',site=site,ref='matched_sllf')
 rows.append([ko[site],f'{int(d.n):,}',f'{d.sampled_gain:+.3f} / {d.ten_min_gain:+.3f}',f'{d.extra_gain_at_ten:+.3f} [{d.ci_low:+.3f}, {d.ci_high:+.3f}]',f'{m.sampled_gain:+.3f} / {m.ten_min_gain:+.3f}'])
tab(['사이트','세션 수','혼합 대비 표집 / 10분','동일 세션의 지연 효과 차이 [95% 구간]','예산 조정 sLLF 대비 표집 / 10분'],rows)
txt('기존 혼합 대비 동일 세션에서 지연만 바꿨을 때 네 사이트의 이득이 모두 감소했다. Boulder는 표집 지연에서 관측된 11개월 모두 기존 혼합보다 좋아졌고 고정 10분 지연에서는 11개월 모두 악화됐다. 충전소 37곳 중 각각 37곳과 7곳에서 평균 이득이 양수였다. NREL은 10개 월 중 고정 지연에서 1개 월만 양수였다. 달력 월·요일과 Boulder 충전소별 결과는 탐색용이며 소표본별 유의성을 주장하지 않는다.')
txt('두 지연 시나리오를 사이트 안에서 차량 구성과 독립적으로 섞는다는 가정 아래, 기존 혼합 대비 평균 이득이 0이 되는 고정 10분 시나리오의 비율은 NREL 73.2%, Caltech 5.3%, JPL 47.6%, Boulder 27.2%다. 두 개의 실험 점을 섞은 기대값이므로 실제 충전기의 지연시간 임계값으로 환산할 수 없다. Caltech 표집 지연의 평균 이득 자체도 작아 5.3%를 운영 기준으로 쓰기 어렵다.')
title('사이트 가중치와 주간 상관')
rows=[]
for r in rr[:2]:
 for lag,nm in [('sampled_capped','표집'),('ten_min','10분')]:
    z=[one('four_week_blocks',lag=lag,ref=r,weighting=k) for k in ['equal_sites','per_session']]
    rows.append([ko[r],nm,*[f'{a.gain:+.3f} [{a.ci_low:+.3f}, {a.ci_high:+.3f}]' for a in z]])
tab(['기준선','모형 지연','사이트 동일 가중 [4주 블록 95% 구간]','세션 수 가중 [4주 블록 95% 구간]'],rows)
txt('Boulder가 전체 세션의 88.5%다. 표집 지연에서 예산 조정 sLLF 대비 사이트 동일 가중은 +0.211, 세션 수 가중은 −0.050 kWh로 방향이 달랐다. 주를 독립으로 재표집하면 후자의 구간은 [−0.090, −0.004], 연속 4주를 함께 묶으면 [−0.117, +0.035]다. 전체 차량 기준에서 어느 정책의 우위도 강하게 단정하기 어렵다. 사이트별 주 구성과 세션 수 가중치를 고정한 구간이며, 새 사이트 모집단에 대한 신뢰구간은 아니다.')
sec(5,'반합성 차량군과 공개 차량군의 분포 차이')
txt('도착 시각·예상 수요·예상 체류·혼잡도의 네 변수 조합으로 일반 합성 차량군을 공개 차량군의 비율에 맞게 다시 가중했다. 아래는 표집 지연에서 양쪽에 존재하는 조합으로 범위를 맞춘 비교다. 유효표본크기(ESS)는 12,288개 합성 행의 가중치 집중도를 측정하며 차량 간 상관은 반영하지 않는다.')
rows=[]
for site in sites:
 a=one('transport',site=site,lag='sampled_capped',dimensions='/'.join(['arrival','demand','dwell','other_connected']),ref='base')
 rows.append([ko[site],f'{a.total_variation:.3f}',p100(a.target_supported_share),p100(a.target_share_synth_cell_n_lt20),f'{a.synthetic_reweight_ESS:,.0f}',f'{a.reweighted_sim_gain:+.3f} / {a.public_common_support_gain:+.3f}'])
tab(['사이트','총변동거리(0~1)','합성 조합에 포함된 비율','합성 20건 미만 조합 비율','재가중 ESS','합성 재가중 / 공개 이득(kWh)'],rows)
txt('Boulder 세션의 99.8%가 합성 자료와 겹치는 조합에 속했지만 66.1%는 합성 예시가 20건도 없는 조합에 몰렸다. 실질적인 가중 표본은 약 39개 차량에 불과했다. 단순 범주 일치율만으로 외부 타당성을 판단하면 위험하다. Caltech는 같은 조건에서 +0.037과 +0.038로 가까웠지만, NREL과 JPL은 재가중한 뒤에도 각각 약 0.326, 0.238 kWh 차이가 남았다. 미관측 요인의 영향과 사이트별 수요 정의 차이는 이 분석에서 분리되지 않는다.')
sec(6,'도착 정보로 손해 차량을 미리 알아낼 수 있는가')
txt('개발 세션 8,192건만 사용해 두 모델을 새로 적합했다. 하나는 차량별 개선량을 예측하고, 다른 하나는 기존 혼합보다 0.1 kWh 넘게 손해 볼 확률을 추정한다. 입력은 도착 시점의 네 가지 범주형 변수다. 깊이 5, 최소 잎 표본 100, 트리 80개의 랜덤포레스트를 사용했다. 평가 차량군과 사이트 결과로 모델·기준점을 다시 고르지 않았다.')
rows=[]
for s in ss:
 a=one('effect_prediction',cohort=s,ref='base'); b=one('harm_prediction',cohort=s,ref='base'); bot=one('effect_ranking',cohort=s,ref='base',rank='bottom'); top=one('effect_ranking',cohort=s,ref='base',rank='top')
 rows.append([ko[s],f'{a.r2_vs_test_mean:.3f}',f'{bot.observed_gain:+.3f} / {top.observed_gain:+.3f}',p100(bot.harm_rate)+' / '+p100(top.harm_rate),f'{b.harm_auc:.3f}',f'{b.brier:.3f}'])
tab(['환경','개선량 예측 R²','예측 하위 / 상위 집단 실제 이득(kWh)','하위 / 상위 집단 손해율','손해 분류 AUROC','Brier 점수'],rows)
txt('개발 자료의 20·80백분위 절단점을 그대로 사용했고 동점 범주는 같이 포함했다. 그룹 평균은 약 −0.51에서 +0.87 kWh로 구분되지만, 개별 개선량의 설명력은 8.5~9.6%다. 모형에서 특정 차량을 골라 개입했을 때의 정책 효과는 이 값으로 대체할 수 없다. 다른 차량과 용량을 공유하기 때문이다.')
txt('외부 사이트에서는 확률 보정이 크게 흔들렸다. Boulder 표집 지연에서 손해율은 예측 22.45%, 재생 결과 0.43%, AUROC 0.229였다. 같은 차량의 지연을 10분으로 바꾸면 실제 재생 손해율은 33.58%가 되고, 도착 정보만 사용하는 예측값은 그대로다. Caltech 10분 지연에서는 예측 21.77%, 재생 52.10%였다. 도착 특성만으로 개별 적용 대상을 정하는 방안은 현재 근거로 채택하기 어렵다.')
sec(7,'어떤 구성요소가 어떤 지표를 바꿨나')
txt('요금별 상한과 여유 전류 설정을 고정하고 계측 규칙을 켜 수치의 출처를 분해했다. 차량당 평균 부족량 감소 가운데 일반 0.167/0.207 kWh(80.4%), 스트레스 0.210/0.244 kWh(86.1%)가 이 단계에서 나왔다. 이 비율은 해당 순서의 대조에만 적용한다. 계측을 켜는 단계는 차당 비용이 1.21·1.67센트 늘었고, 먼저 적용한 요금·배분 설정에서 4.38·4.51센트 절약해 완성 정책의 총비용은 감소했다.')
txt('반합성 일반 차량을 모형의 실제 반응 지연으로 사후 분류했을 때, 지연 0·5·10·15분에서 기존 혼합 대비 이득은 각각 +0.506, −0.049, −0.556, −0.650 kWh였다. 스트레스에서는 +0.380, +0.007, −0.015, −0.100 kWh였고 지연이 있는 세 집단의 개별 구간은 모두 0을 포함했다. 이 지연값은 시뮬레이터가 알고 있는 값이다. 실시간 의사결정에 쓸 수 있는 관측값으로 취급하지 않았다.')
txt('별도 15분 설계의 16개 조합과 5개 학습 시드에서 ABC 기반 복원·이연 표적을 켜면 일반·스트레스 평균 부족량이 0.00256·0.00242 kWh 줄었다. 전력 상별 경쟁 특징과의 2요인 상호작용도 −0.00217·−0.00199 kWh였다. 같은 방향 표적의 Boulder 재생 주효과는 +0.00082 kWh로 부호가 바뀌었다. 5분 제어기에서는 조건부 검사와 전수 정확 검사가 유보 2,048일 모두에서 같은 행동을 골랐지만, 단일 위험 점수 대비 평균 부족량의 추가 이득은 확정되지 않았다. 15분 요인 결과와 5분 정책 성과는 독립된 대조다.')
txt('합성 관측기 시험에서는 지시 상한 때문에 실제 수용 전류가 가려지는 현상을 반영했을 때 7개 조건 모두에서 MAE가 개선됐다. 개선 폭은 테이퍼 1.820 A에서 회복 6.527 A까지였다. 이 처리 위에 PHT 기회 시계를 더한 차이는 조건별 −0.007~+0.008 A였다. 명목 80% 구간은 평균 약 94.5%를 포함해 보수적이었다. 전류 추정 오차 감소를 같은 비율의 공급량 증가로 해석하면 안 된다.')
txt('실측 전류를 평가한 별도 Caltech 2020년 46개 충전 기록·302개 구간에서 지시 전환 시 LSTM을 결합한 예측기는 직전값 유지 0.945 A를 0.733 A로 낮췄다(22.48%). 물리 규칙만 쓴 0.785 A 대비 추가 개선 구간은 0을 포함했다. 또 다른 5분 전환 규칙 시험에서는 Caltech의 전환 구간 48개에서 직전값 대비 MAE가 0.774 A 줄었고 안정 구간 957개에서는 두 규칙의 예측이 일치했다. JPL 전환 구간 124개에서는 점추정이 0.187 A 악화됐고 구간은 0을 포함했다. 두 시험의 차량 선택 기준과 예측기는 다르며 표본 수를 합산하지 않았다.')
sec(8,'판정과 남은 불확실성')
tab(['운영 질문','현재 판정','판정 근거'],[
['기존 혼합 대비 평균 부족량과 비용을 줄이는가','반합성 평가에서 확인','평균 부족량 −2.34%, −2.74%. 기존 혼합 대비 두 환경에서 비용 감소.'],
['같은 예산으로 평균 에너지 부족을 가장 적게 만드는가','우위 미확정','예산 조정 sLLF 대비 짝지은 평균 부족량 차이의 95% 구간이 두 환경 모두 0을 포함하며, 유보 표본 지출도 다르다.'],
['더 많은 차량이 목표에 도달하는가','반합성 평가에서 확인','목표 오차 허용량 다섯 수준 모두에서 예산 조정 sLLF 대비 순충족률 상승.'],
['가장 손해 보는 고객도 보호하는가','기존 기준 미달','손실 집중 지표와 4시간 v2 대비 손해 차량 비율이 모두 악화.'],
['어느 사이트든 바로 적용할 수 있는가','현장 효과 미확인','모의 지연·표본 가중치·수요 정의에 결과가 민감. 실제 배치한 정책의 결과는 없음.'],
['무엇을 먼저 고칠 근거가 있는가','반응 지연과 저녁 단기 체류','지연은 동일 이력에서 바꾸면 네 사이트 모두 악화. 저녁 단기 체류는 두 합성 환경에서 일관되게 손해.']])
txt('다음 비교에서 가장 정보가 큰 대조는 동일 요금·설비에서 기존 혼합, 문헌의 ACN rampdown, 현재 계측 정책, 지시 변경 후 반응 도달을 확인하는 후보를 같은 날의 전체 차량으로 재생하는 것이다. 저녁 단기 체류 차량을 보호하는 방식은 예정 출차 전 최소 공급량을 제약으로 적용해 별도 검증할 수 있다. 최대 손실·목표 충족률·평균 부족량·비용과 지연 관측 실패율을 함께 기록해야 효과와 교환관계를 분리할 수 있다.')
sec(9,'자료와 재현 방법')
txt('입력은 이전 실험의 동결 정책과 차량별 정책 결과다. 이번 분석에서는 위험 모델 두 종류를 새로 학습하고 손익·구성비·시간 민감도·외부 이전 등을 재계산했다. 충전소에 정책을 배포해 얻은 무작위 A/B 결과 또는 사업자 실청구 비용은 없다. 인구통계 속성, 반복 운전자 식별자, 정책별 현장 개입 결과가 없어 보호집단 공정성, 고객 유지율, 장기 누적 효과, 실제 수익은 추정할 수 없다.')
txt('각 차량은 같은 날의 여러 정책 결과와 수평으로 짝지었다. 모의 날짜 키의 중복, 패널 정렬, 세션 수, 결측, 음수 부족량, 차량별 합계와 저장된 일별·패널별 값의 일치를 검사했다. 공개 자료는 사이트·날짜·충전소·차량 슬롯으로 두 지연 조건이 일대일 대응됨을 확인했다. 반복되는 차량 특성이나 0 kWh는 중복 차량으로 제거하지 않았다. 두 지연 조건의 51,966행은 고유 평가 세션 25,983건이다.')
txt('새 구간은 고정 시드 5,000회 짝 부트스트랩으로 추정했다. 합성은 독립 패널, 공개 기록은 사이트 안의 주를 재표집했다. 4주 민감도 분석은 빈 달력 주를 포함한 원형 이동 블록을 사용하고, 네 사이트의 가중치는 고정했다. 30건 또는 8클러스터 미만의 차량별 구간은 비워 두었다. 얇은 집단·시점별 점추정은 탐색적이다. 다른 기간을 대상으로 하는 무조건적 보장이나 0건 위반에 대한 안전 인증은 아니다.')
txt('주요 원자료는 다음과 같다. <a href="https://chatgpt.com/library?file_id=libfile_fde3_f-2ec6dd8f45a4819187abf6e30a69b64a_ff6a3d996f2c8191b0fad313f27925d8&account_id=personal">5분 재배분 실행 패키지</a> · <a href="https://chatgpt.com/library?file_id=libfile_fde3_f-2d14b7028bdc8191aca580ca4d07d0d7_ff6a3d996f2c8191b0fad313f27925d8&account_id=personal">차량별 하위집단 자료</a> · <a href="https://chatgpt.com/library?file_id=libfile_fde3_f-09386eefc6a481918fa1fc9c3994262f_ff6a3d996f2c8191b0fad313f27925d8&account_id=personal">알고리즘 및 관측기 검증</a>.')
catalog={
'distribution':'차량별 이득 분포·분위수·양쪽 손익','gain_thresholds':'차량별 이득·손실 임계값','service_transitions':'충족 허용량과 서비스 전환','stability':'패널·주 제거 민감도','all_slices':'전체 단일·교차 집단 및 Holm 검정','driver_attribution':'집단별 순이득 분해와 오차 진단','policy_frontier':'정책별 비용·에너지·서비스 파레토','policy_contrasts':'정책별 주요 지표 짝비교','component_path':'계측과 요금 설정 단계별 대조','mix_decomposition':'차량 구성 변화와 집단 내부 변화','effect_prediction':'차량별 이득 예측의 표본 외 성능','effect_ranking':'예측 상·하위 차량군','public_time':'공개 사이트 월·요일·충전소','delay_sensitivity':'동일 차량군 지연 민감도·손익분기','transport':'재가중 분포 이전과 유효표본','public_weighting':'사이트·세션 가중, 주 재표집','four_week_blocks':'4주 블록 재표집','factorial_effects':'4개 알고리즘 요인과 2요인 상호작용','risk_reliability':'손해 확률 구간별 보정','harm_prediction':'손해 예측 분류·확률 보정','economics':'목표 충족 순증당 비용','observer_conditions':'잠재 수용 전류 관측기 조건별 성능','observer_ablations':'검열 처리·PHT 시계 개별 효과','telemetry_trace_weights':'실측 전류 기록·구간 가중 민감도','historical_current_horizons':'기존 실측 전류 시계열 예측의 전환·예측시점','prior_locked_slices':'기존 개발 자료에서 고른 집단의 합성 성능','prior_holm':'선행 분석의 204개 보정 검정','public_locked_slices':'고정 집단의 공개 사이트별 결과','public_cost_service':'공개 이력 재생의 비용·충족률·부족량','quality':'자료 품질과 평가 표본'}
assert set(catalog)==set(tables)
sec(10,'세부 결과표')
txt('표를 선택하거나 행 안의 값을 검색할 수 있다. CSV는 전체 행과 계산 정밀도를 보존한다. cohort의 confirmation은 일반, base는 기존 혼합, matched_sllf는 예산 조정, plain_sllf는 표준 제약형 sLLF다. gain은 기준선 부족량에서 후보 부족량을 뺀 값, delta는 후보 지표에서 기준 지표를 뺀 값이다. pp가 붙은 값은 %p이고 나머지 비율은 0~1 단위다. 공란은 표본이 작거나 정의할 수 없는 값이다.')
txt('조건부 손해율은 0.1 kWh 초과를 사용한다. C는 관측 검열, T는 PHT 충전 기회 시간, G는 전력 상별 경쟁 특징, D는 비대칭 행동 표적이다. lag_steps의 1은 5분이다. total_variation은 0~1, ESS는 재가중한 기준 차량의 유효 개수다. public_time의 weekday는 월요일 0에서 일요일 6까지다. weekday·station·월별 행은 여러 집단에 걸친 개별 탐색 결과다.')
parts.append('<div class="controls"><label>결과표 <select id="tablepick">'+''.join(f'<option value="{k}">{html.escape(nm)}</option>' for k,nm in catalog.items())+'</select></label> <label>행 검색 <input id="rowfilter" type="search"></label> <button id="download" type="button">현재 표 전체 CSV 내려받기</button></div><p id="count" aria-live="polite"></p><div id="detail" class="sc grid"></div>')
data={k:{'cols':list(tables[k].columns),'rows':json.loads(tables[k].to_json(orient='values',double_precision=15))} for k in catalog}
js="""
const obj=JSON.parse(document.getElementById('payload').textContent),pick=document.getElementById('tablepick'),q=document.getElementById('rowfilter'),dest=document.getElementById('detail');
function show(){let d=obj[pick.value],v=q.value.toLowerCase(),rr=d.rows.filter(r=>r.some(x=>String(x??'').toLowerCase().includes(v)));const t=document.createElement('table'),head=t.createTHead().insertRow();
for(const c of d.cols){const h=document.createElement('th');h.textContent=c;head.append(h)}
const body=t.createTBody();for(const r of rr){let tr=body.insertRow();for(const v of r){tr.insertCell().textContent=v==null?'':typeof v==='number'&&!Number.isInteger(v)?Number(v.toPrecision(6)).toString():String(v)}}dest.replaceChildren(t);document.getElementById('count').textContent=rr.length+' / '+d.rows.length+'행';}
pick.onchange=show;q.oninput=show;document.getElementById('download').onclick=()=>{let d=obj[pick.value],a=document.createElement('a');const data=[d.cols,...d.rows].map(r=>r.map(v=>'"'+String(v??'').replaceAll('"','""')+'"').join(',')).join('\u005cr\u005cn');const u=URL.createObjectURL(new Blob(['\uFEFF',data],{type:'text/csv;charset=utf-8'}));a.href=u;a.download=pick.value+'.csv';a.click();setTimeout(()=>URL.revokeObjectURL(u),5000);};show();
"""
style="""html{scroll-behavior:smooth}body{background:#f6f8f7;color:#1b2b32;font:16px/1.73 system-ui,'Malgun Gothic',sans-serif;margin:0 auto;max-width:1080px;padding:38px 20px}main{background:#fff;padding:3.6% 4.6%;border:1px solid #dce4e0}h1{font-size:clamp(26px,4vw,40px);letter-spacing:-.055em;line-height:1.25;margin:.55em 0}h2{margin:2.1em 0 .65em;border-top:2px solid #254e47;padding-top:.9em;color:#174c43;line-height:1.4;font-size:1.45rem}h3{font-size:1.12rem}p{margin:.7em 0}table{border-collapse:collapse;font-size:.9rem;width:100%;font-variant-numeric:tabular-nums}th,td{padding:.52em .7em;border-bottom:1px solid #dce3e1;text-align:left}th{background:#eaf2ee;color:#24463b;font-weight:650}td:first-child{font-weight:550}tr:nth-child(even){background:#f8faf9}.sc{overflow:auto;margin:1em 0}.grid{max-height:540px;border:1px solid #dce3e1}.grid th{position:sticky;top:0}.grid td,.grid th{white-space:nowrap}h1+p{color:#40534c}figure{max-width:760px;margin:1em auto}svg{width:100%;height:auto}figcaption,.muted{color:#53635c;font-size:.88rem}a{color:#146557}.controls{display:flex;align-items:end;gap:.8em;flex-wrap:wrap}.controls label{font-size:.84rem}select,input,button{font:inherit;padding:.4em .6em;border:1px solid #9aaba4;background:#fff;border-radius:4px}button{cursor:pointer;color:#125342}nav{font-size:.88rem;margin:1.4em 0}nav a{margin-right:.9em;display:inline-block}header{border-bottom:1px solid #bbc9c3;padding-bottom:1em}@media print{body,main{margin:0;border:0;background:white;padding:0}.grid,.controls,#s10~*,nav{display:none}figure,table{break-inside:avoid}}"""
nav=' '.join(f'<a href="#s{i}">{html.escape(t)}</a>' for i,t in enumerate(['손익 분포','차량군','충족률','지연·사이트','분포 이전','피해 예측','구성요소','운영 판정','검증 기준','결과표'],1))
content=''.join(parts)
out='<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>TwinResolve 충전 정책 운영 분석</title><style>'+style+'</style><main><header><div class="muted">TwinResolve · 2026년 11월 20일</div><h1>충전 재배분으로 이득을 얻은 차량과 손해를 본 차량</h1><p>기존 혼합 정책 대비 전체 부족량은 일반 2.34%, 스트레스 2.74% 줄었다. 일반 환경에서는 오전 저혼잡 차량 24.1%가 전체 순이득의 95.7%를 차지했다. 예산 조정 sLLF 대비 가장 일관된 이점은 충전 목표를 달성한 차량 수였다. 공개 기록에서는 충전기 반응 지연과 사이트 가중치에 따라 결론이 바뀌었다.</p><nav>'+nav+'</nav></header>'+content+'</main><script type="application/json" id="payload">'+json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('</','<\\/')+'</script><script>'+js+'</script></html>'
(here/'TwinResolve_Operating_Analysis_KO.html').write_text(out)
