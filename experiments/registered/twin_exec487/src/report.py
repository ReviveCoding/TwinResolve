"""Build the Korean results report from locked numeric outputs."""
from pathlib import Path
import numpy as np,pandas as pd,json
R=Path(__file__).resolve().parents[1];D=R/'data';O=R/'results';F=R/'delivery';F.mkdir(exist_ok=True)
def rd(path):return pd.read_csv(O/path)
def fn(x,d=3):return f'{x:,.{d}f}'
def ci(x,l,h,d=3):return f'{fn(x,d)} [{fn(l,d)}, {fn(h,d)}]'
def table(cols,rows):
 return '\n'.join(['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])
def par(*a):return '\n\n'.join(a)
def main():
 l=rd('execution_ledger.csv');met=rd('operating_metrics.csv').set_index('cell_id');x=rd('contrasts_integrated.csv').set_index('contrast');f=rd('field.csv').set_index('id');cc=rd('component_contrasts.csv');m=rd('match_audit.csv');sites=rd('site_paired_summary.csv');native=rd('native_independent.csv');nr=rd('native_independent_contrasts.csv');ni=rd('native_independent_paired_days.csv');lat=rd('compiled_decision_latency.csv');epochs=json.load(open(O/'field_epochs.json'));ev=rd('intervals.csv');pulse=rd('pulse.csv').set_index('id');v=rd('mechanism_contrasts.csv').set_index('id');qs=rd('query_break_even.csv');quant=rd('stochastic_snapshot.csv');rolling=rd('rolling_joint_reference.csv')
 tags={'normal':'정상','stress':'스트레스'};stats=l.status.value_counts().to_dict();N=stats['matched_execution']+stats['limited_execution']
 def getq(frame,**kwargs):
    mask=np.ones(len(frame),bool)
    for k,w in kwargs.items():mask&=(frame[k]==w).to_numpy()
    return frame[mask].iloc[0]
 def b(env,arm):return met.loc['B.'+env+'.'+arm]
 def pw(id):return np.load(O/'panel'/id)['panels']
 rawint=x.loc['release.normal.H0735.FULL'];bad=x.loc['release.stress.H0735.FULL'];h0=b('normal','H0735');h1=b('stress','H0735')
 for env in tags:
    assert 'FULLintegrated' in met.loc['B.'+env+'.FULL','implementation']
 issues=l.loc[l.status.isin(['matched_execution','limited_execution']),'issued_violations'].dropna(); assert not l.status.eq('pending').any() and len(x)==46
 t=[]
 t+=['# TwinResolve 전기차 충전 제어 실험 결과','2026년 11월 20일 | 등록된 487조건, 15개 실험군','## 1. 운영 판단']
 t+=[f'통합 정책(FULL)은 고정 H@0.735 대비 세션당 평균 미충전량을 정상 {fn(rawint.gain)}kWh, 스트레스 {fn(bad.gain)}kWh 줄였다. 같은 차에 더 많은 전력을 공급하는 데 든 추가 전력비는 각각 {fn(rawint.delta_cost,4)}달러와 {fn(bad.delta_cost,4)}달러였다. 사전 비용 한도는 추가비용의 95% 신뢰구간 상한 0.0200달러다. 두 환경과 여섯 대조군을 함께 고려한 운영 채택 기준을 충족하지 못했다.',
 f'등록표 487행을 대조해 {N}개에 실행 수치를 기록했다. {stats["matched_execution"]}개는 대장에 명시한 자료·방법·범위에서 등록 조건과 일치했고, {stats["limited_execution"]}개는 표본, 예측창, 제어기 이식 또는 목적함수에 차이가 있었다. 33개 NREL 조건에는 이전 시험 이후의 공개 세션이 없었다. 전향적 현장시험 2개에는 운영기관의 참여, 무작위 배정과 실계량 기록이 필요했다. 과거 262,144세션 조건 1개는 보관된 집계만 확인했다. 같은 차량군을 여러 정책으로 재생한 횟수는 독립 표본 수에 더하지 않았다.',
 '동일 기본 계획에서 차량 간 재배분은 미충전량을 줄였다. 반면 이 계획에서 물리식을 두 시간축 LSTM으로 바꾸면 정상·스트레스 모두 미충전량이 늘었다. Office 1 현장 전류 예측에서는 물리식 잔차를 학습한 부스팅이 가장 낮은 오차를 기록했다. 현장 예측 오차, 모의 운영 효과 및 현장 정책의 인과효과는 서로 다른 평가 대상이다.']
 names=['H0735','select38','mix50','frozen1','frozen4','old4h','neutral6h','tariff6h','costmix','uniformJoint','sameInfoJoint','RR','EDF','LLF','sLLFgrid','P0M','P1M','P0T','P1T','FULL']
 out=[]
 for a in names:
    s,n=b('normal',a),b('stress',a);out.append([a,fn(s.mean_unmet),fn(h0.mean_unmet-s.mean_unmet),fn(s.mean_cost-h0.mean_cost,4),fn(n.mean_unmet),fn(h1.mean_unmet-n.mean_unmet),fn(n.mean_cost-h1.mean_cost,4)])
 t+=['## 2. 같은 차량군에서의 운영 비교','정상 3,212패널(411,136세션), 스트레스 3,927패널(502,656세션)을 모든 대규모 정책이 공유했다. 패널 하나는 과거 이력을 공유하는 8사례, 사례당 2미래일, 일당 8차량이다. 미충전량 U는 잠재 수요에서 실제 모의 공급량을 뺀 양의 부분이다. 개선은 H의 U에서 각 정책의 U를 뺀 값이며, 비용 차이는 정책의 전력비에서 H의 전력비를 뺀 값이다. H의 절대 전력비는 정상 '+fn(h0.mean_cost,4)+'달러, 스트레스 '+fn(h1.mean_cost,4)+'달러/세션이었다.',
 table(['정책','정상 U (kWh)','정상 개선 (kWh)','정상 비용 차 ($)','스트레스 U','스트레스 개선','스트레스 비용 차 ($)'],out),
 '고정 H는 체류시간·요청량을 0.735 강도로 보정한다. select38은 동결한 세 가지 시드의 행동 선택 결과를 패널 안에서 평균했다. frozen1·frozen4는 기존 정책의 검토 횟수를 달리했다. sLLFgrid는 위상·급전선·포트 한도에 맞춘 평활 최소 여유시간 우선 제어기다. P0는 방향별 물리식, P1은 두 시간축 LSTM과 상하 방향 잔차, M은 6시간 계획, T는 같은 계획에 국소 재배분을 추가한다. FULL은 P1T에 그래프, 5분 공급 보정, 공동 기록 선택을 결합했다.']
 rows=[]
 for e in tags:
    for aa in ('H0735','select38','frozen4','P0M','sLLFgrid'):
        c=x.loc[f'release.{e}.{aa}.FULL'];rows.append([tags[e],aa,ci(c.gain,c.lo,c.hi,4),fn(c.simul_lo,4),ci(c.delta_cost,c.cost_lo,c.cost_hi,4),fn(c.simul_cost_hi,4)])
 t+=[table(['환경','FULL의 대조군','U 개선 및 95% 구간','동시 하한','추가 전력비 및 95% 구간','비용 동시 상한'],rows),
 '개발 256패널에서 H와 frozen4 차이의 표준편차가 0.14090·0.15580kWh/세션이었다. 개선 0.01kWh, 검정력 80%, 34개 보정 비교로 표본을 정했다. 같은 패널 내부의 정책 차이를 사용해 일반 구간은 10,000회, 귀무가설의 학생화 부트스트랩은 50,000회 재표집했다. 34개 지정 가설을 한 묶음으로 Holm 보정했고, 원 코드 ASA-QC의 전수 표본이 없는 두 비교는 보정 계산에서 p=1 자리를 유지했다. 동시 구간에는 Bonferroni 분위를 사용했다. 46개 대비 중 44개에 전체 패널의 수치가 있다. 모형 근사에 따른 구조적 오차는 이 구간에 포함되지 않는다.',
 '### 공개 원 코드의 별도 짝비교',
 '핀으로 고정한 ASA-QC, ASA-PM, SustainGym MPC를 정상·스트레스에서 각각 독립 패널 48개, 패널마다 균일하게 뽑은 하루에 직접 실행했다. 각 비교 정책도 같은 차량, 같은 날에 다시 실행했다. 별도의 첫 패널에서도 조건당 16일을 실행했다. 이 두 표본의 하루 수와 전체 합성 패널 수는 다르다.']
 ro=[]
 for a in ['ASAQC','ASAPM','sustainMPC','sLLFgrid','frozen4','FULLintegrated']:
    for e in tags:
        z=ni[(ni.env==e)&(ni.arm==a)];g=nr[(nr.regime==e)&(nr.reference==a)]
        ro.append([tags[e],a,len(z),fn(z.unmet.mean()),fn(z.cost.mean(),4),ci(g.iloc[0].gain_vs_reference,g.iloc[0].lo,g.iloc[0].hi) if len(g) else '기준'])
 t+=[table(['환경','정책','독립 패널·일','미충전 kWh/세션','전력비 $/세션','FULL의 U 개선 및 95% 구간'],ro),
 f'세 원 코드의 독립 표본은 {len(native)} 정책·일, 실제 온라인 최적화 호출 {native.solves.sum():,}회였다. 솔버 실패 후 대체 행동 {native.fallback.sum():,}회, 발행한 위상·급전선 제약 위반 {native.violations.sum():,}회였다. 연속 제안에서 8A 격자로의 공통 투영을 적용했다. ASA-PM에는 예시 수요요금과 합성일 시작 피크를 사용했다. 표의 비용은 전력량 요금이다. 월간 최대수요 요금과 실제 수익은 이 자료에서 평가할 수 없다.',
 '소형 공개 예제 9개에서 첫 지시 혹은 목적값이 검산을 통과했다. 추가로 공개 코드의 회귀 검정 17개와 연속 sLLF 스칼라 사례 40개를 확인했다. 같은 합성 첫 패널 16일에서 대규모 ASA-QC 이식본의 U는 원 코드보다 정상 0.8073, 스트레스 0.6852kWh/세션 높았다. SustainGym MPC도 각각 0.7306, 0.6785kWh 높았다. 이식본의 출력을 전체 패널의 공개 원 코드 대비로 사용하면 결론이 달라질 수 있다.']
 t+=['## 3. 예측, 재배분, 조회가 각각 기여한 양']
 groups=[('예측기 P0M→P1M','factor.{e}.P0M.P1M'),('예측기 P0T→P1T','factor.{e}.P0T.P1T'),('물리식 고정 M→T','factor.{e}.P0M.P0T'),('LSTM 고정 M→T','factor.{e}.P1M.P1T'),('예측기×제어기 상호작용','interaction.{e}'),('1회→4회, PHT+ABC','component.{e}.pht_pairedABC_1.pht_pairedABC_4'),('벽시계→PHT, 같은 ABC','component.{e}.wall_pairedABC_4.pht_pairedABC_4'),('직접 순이득→ABC, 같은 PHT','component.{e}.pht_direct_4.pht_pairedABC_4'),('개입률 일치 직접→ABC','component.{e}.directRate.pht_pairedABC_4'),('피해율 일치 직접→ABC','component.{e}.directHarm.pht_pairedABC_4'),('독립 미래→같은 미래 표적','component.{e}.independentWorld.pht_pairedABC_4')]
 rs=[]
 for label,id in groups:
    vals=[]
    for e in tags:
        c=x.loc[id.format(e=e)];vals.append(ci(c.gain,c.lo,c.hi,5))
    rs.append([label,*vals])
 t += [table(['바꾼 요소','정상 U 개선 및 95% 구간 (kWh/세션)','스트레스 U 개선 및 95% 구간'],rs),
 'ABC는 같은 잠재 차량·같은 미래에서 후보를 실제로 실행해 각 차량의 이득과 피해를 분리해 학습했다. 같은 입력과 L2 벌점의 선형 회귀에서는 두 헤드 차이가 순이득 회귀와 대수적으로 같아질 수 있다. 여기서는 비음수 절단, 후보 선택, 이연 장부가 행동을 바꿀 수 있다. 수혜·피해를 독립 미래로 바꾼 대조에는 다른 미래에서 같은 후보를 찾지 못해 훈련 표본 전체에서 대체한 사례가 정상 8,583개, 스트레스 8,414개였다. 이 대비에는 후보 구성 차이도 포함된다.']
 rows=[[tags[q.regime],q.control,fn(100*q.ABC_action_per_check,2),fn(100*q.control_action_per_check,2),fn(100*q.ABC_session_harm_vs_H,2),fn(100*q.control_session_harm_vs_H,2)] for q in m.itertuples()]
 t+=[table(['환경','매칭 대조','ABC 개입/검토 (%)','대조 개입/검토 (%)','ABC의 H 대비 피해 세션 (%)','대조의 H 대비 피해 세션 (%)'],rows),
 '보정 표본에서 직접 모델의 문턱을 따로 고정했다. 위 피해율은 H보다 0.1kWh 넘게 손해 본 시험 세션 비율이다. 보정에 사용한 후보 단위 피해와 집계 단위가 다르다. 직접 개입률 맞춤과 직접 피해율 맞춤 대조에서 해당 시험 지표의 절대 차이는 각각 두 환경 모두 1퍼센트포인트 이내였다. 패널당 128대 차량의 상위 10% 피해 평균도 원자료에 제공한다.',
 '### 그래프, 장부, 정보의 가치']
 rg=[]
 for ee in ('normal','phaseBottleneck'):
    for arm in ('set','graph','shuffle','noPhase','noFeeder','tcnSet','statExact','lstmExact','resetDebt','independentRepair','finiteDiff'):
        z=met.loc['G.'+ee+'.'+arm];rg.append([ee,arm,fn(z.mean_unmet,5),fn(z.mean_cost,5),fn(z.mean_transfers_per_day,4)])
 t+=[table(['환경','재배분 점수·복원','U','비용','하루 실제 개입'],rg),
 '차량별 동일 LSTM 인코더를 공유하고, 후보 제공자·수혜자와 같은 위상 및 급전선 이웃을 집계했다. 정상 훈련 후보 26,837개에서 같은 크기의 집합 모형과 비교했다. 위상을 제거한 모형과 집합 모형은 이 구현에서 같은 입력 집계가 된다. 배선 간선 순열 및 피더 제거도 비교했다. 다섯 가지 복원 규칙은 32시나리오에서 같은 향후 3슬롯으로 미룬 공급을 동시에 되돌릴 수 있는지 검사했다. 통계 예측 복원은 정상에서 하루 약 4회 검토 중 약 0.016회만 행동했다. 비슷한 U가 나온 주요 원인으로 낮은 개입 빈도를 확인했다.',
 '고정 지연의 총량 판독만 허용했을 때 지연 식별률은 긴 펄스 82.27%, 같은 길이 반복 92.94%, 길이를 달리한 쌍 90.70%였다. 구체적인 정답률과 재배분 오류는 P군 18개 모두 pulse.csv에 있다. 모델이 정확하고 잡음이 없는 경우의 차분식은 232개 원 사례에서 재현됐다. 각 조건에 짝지은 새 8,192사례를 주면 두 차량 조회의 적응 방식이 가장 좋은 고정 기록 종류를 확실히 넘지 못했다.']
 rows=[]
 for env in ['hard','smooth','lateMissing']:
    ids=[i for i in v.index if str(i).startswith('V.'+env+'.') and 'joint' in str(i).lower()]
    for i in ids:
        z=v.loc[i];rows.append([i,ci(z.gain_vs_reference_A_slot,z.lo,z.hi,4)])
 if rows:t.append(table(['두 차량에서 공동 조회 대 고정 종류','후회 감소 (A·슬롯), 짝지은 95% 구간'],rows))
 rt=[]
 for e in tags:
    for name in ['none','fixedType_4','joint_2','joint_4','noContrast_4']:
        mm=met.loc['Q.'+e+'.'+name];base=met.loc['Q.'+e+'.none'];rr=qs[(qs.regime==e)&(qs.arm==name)]
        rt.append([tags[e],name,fn(mm.mean_unmet,5),fn(base.mean_unmet-mm.mean_unmet,5),fn(rr.iloc[0].break_even_kWh_equivalent_per_query,4) if len(rr) else '해당 없음'])
 t += [table(['환경','차량군 조회 정책','U','미조회 대비 개선','조회 1건당 손익분기 가치 (kWh 상당)'],rt),
 '차량군 조회는 기록을 읽기 전에 8사례의 3가지 묶음(체류·요청, 반복 펄스, 차등 펄스)의 효용을 예측한다. 각 묶음은 두 수치를 제공한다. 보관된 기록의 가용성, 고정 종류 개발 선택, 2·4회 예산을 적용했다. 표의 손익분기는 두 모의 미래 중 하루가 실현되는 경우다. 패널당 8사례×8차량=64세션에서 발생할 이득을 그 패널의 실제 조회 수로 나눴다. 두 날짜에 같은 기록을 재사용하는 경우의 값도 query_break_even.csv에 따로 계산했다. 달러 환산에는 서비스의 금전 가치가 추가로 필요하다. 음수는 조회가 무료여도 미조회보다 손해였음을 뜻한다.']
 t+=['## 4. 현장에서 관측한 지시 전류와 예측 오차',
 '원천 공개 로그 1,624개를 고정 커밋에서 받았다. 이전 201개 파일과 경로 중복은 0개였다. Caltech 392개, JPL 378개, Office 1 854개다. Caltech에서 주 순서대로 훈련 311사건/65세션, 개발 11/2, 보정 72/3, 시험 49/9였다. 시험에는 자료가 있는 주가 네 개뿐이다. Office 1의 4,816사건/698세션/85주는 학습이나 보정에 쓰지 않았다. 별도 JPL의 6,237사건/310세션/25주에서 이전 표본에는 없던 공통 지시·실측을 확인했다. Caltech의 새 파형은 2020년이라 프로젝트에서 이미 살펴본 2021년 접속 자료 이후의 달력 검증에는 해당하지 않는다.']
 rr=[]
 for env,label in [('futureWeeks','Caltech 시간순'),('unseenSite','Office 1 외부'),('transferJPL','JPL 이전')]:
    for arm in ('physical','tree','treeRes','lstmWall','lstmDualABC','tcn'):
        z=f.loc['F.'+env+'.'+arm];rr.append([label,arm,fn(z.mae_A),ci(z.gain_vs_phys,z.gain_lo,z.gain_hi),int(z.five_min_n),fn(z.five_min_Ah,4)])
 t +=[table(['현장 자료','예측기','세션 평균 MAE (A)','물리식 대비 MAE 감소 및 주별 95% 구간 (A)','완전 5분 사건','5분 MAE (Ah)'],rr),
 '각 사건에서 4·12·24초 오차를 구하고 사건→세션 순으로 평균했다. 신경망은 17·43·97 시드 앙상블을 주 분석으로 사용하고 131·211 시드도 따로 실행했다. 5분량은 8초가 넘는 결측이 없고 지시가 유지된 경우만 실측 적분했다. 24초 이후에는 모든 모델에 같은 물리식 꼬리를 썼다. 208V로 환산한 kWh 오차는 가정 전압 결과이며 실측 전압 검증 기록은 없다. 4주만 있는 Caltech의 4주 블록 재표집은 가용 블록이 한 개라 구간이 퇴화한다. 외부 85주에서는 2·4주 블록 민감도도 제공했다.',
 'E군의 목표 90% 구간에서 팽창 후 보정은 모의 피복률 92.10%, 평균 폭 14.50A였다. 같은 방법의 Caltech 실측 피복률은 77.55%, 폭 14.44A였다. 같은 49사건에서 단순 잔차 구간은 95.92%, 폭 14.54A였다. FULL의 5분 보정에는 기간 내 완전한 보정 사건 21개가 있었다. 각 그룹에 고정 폭 w를 더하고 오차에서 같은 w를 뺀 분위수를 쓰면 w+Q(e−w)=Q(e)가 된다. 이 운영 이식에서 팽창 자체의 독립적 이득을 주장할 수 없다.']
 guards=rd('historical_release_guards.csv');gr=[]
 for e in tags:
    cols=[]
    for k in ('gain_kWh','extra_cost','service_gain_pp','harm_vs_seedmean_over_point1','mean_seedwise_harm_over_point1'):
        z=getq(guards,regime=e,metric=k);scale=100 if k.endswith('point1') else 1;cols.append(ci(scale*z.value,scale*z.lo,scale*z.hi,3))
    gr.append([tags[e],*cols])
 t+=['### 이전 4시간 제어기의 서비스·피해 기준',table(['환경','FULL의 U 감소','추가비 ($)','충족률 변화 (%p)','0.1kWh 초과 피해율 (%)','시드별로 계산한 피해율 (%)'],gr),'차량별 검산에서 이전 커널이 내보낸 값은 공급량으로 확인됐다. 초기 6개 정책 표에 잘못 계산된 부차 피해 지표는 잠재 수요에서 공급량을 뺀 후 재산출했다. 각 정책·일의 차량 평균이 원래 미충전량과 일치하는지 검사했다. 수정 전후의 영향은 legacy_harm_correction.csv에 있다. 평균 미충전량·비용과 판정표의 주 대비는 같은 값을 유지했다. 기존 4시간 v2의 3개 시드와 최종 통합 제어기를 같은 패널·하루·차량에 다시 적용했다. 주 피해율은 각 차량의 이전 시드 평균 미충전량을 기준으로 한다. 비선형 문턱의 영향을 보이기 위해 시드별로 판정한 뒤 평균한 피해율도 제공했다. 등록 기준은 서비스 충족률 차이의 하한 −0.15%p, 피해율 상한 18%다. 두 수치의 구간은 10,000회 짝지은 패널 재표집을 사용했다.']
 initial=rd('old4h_initial_invalid_guard_diagnostic.csv');cr=[]
 for e in tags:
    for k,kk,scale in [('harm_vs_seedmean_over_point1','0.1kWh 초과 피해율 (%)',100),('mean_within_panel_CVaR10','최악 10% 평균 추가 미충전 (kWh)',1)]:
        i0=getq(initial,regime=e,metric=k);i1=getq(guards,regime=e,metric=k);cr.append([tags[e],kk,fn(i0.value*scale,3),ci(i1.value*scale,i1.lo*scale,i1.hi*scale,3)])
 t.append(table(['환경','4시간 기준 차량별 피해 지표','검수 전 값 (무효)','정정값 및 95% 구간'],cr))
 t.append('정정 후 이전 4시간 v2보다 0.1kWh 넘게 덜 받은 차량은 정상 24.49%, 스트레스 23.76%였다. 두 환경 모두 사전 상한 18%를 넘었다. 전체 충족률은 각각 0.652%p, 1.253%p 상승했다. 평균 충족률과 개별 차량의 손실을 동시에 확인해야 하는 이유가 이 비교에서 드러난다.')
 t.append('## 5. 비용 민감도와 스트레스')
 rr=[]
 for e in tags:
    for mval in ['0','half','1','2']:
        v0=cc[(cc.family=='C')&(cc.candidate=='C.'+e+'.FULL_'+mval)].iloc[0];mm=met.loc['C.'+e+'.FULL_'+mval]
        rr.append([tags[e],mval,fn(mm.mean_unmet),fn(v0.gain_kWh),ci(v0.extra_USD,v0.extra_USD_lo,v0.extra_USD_hi,4),'통과' if v0.extra_USD_hi<=.02 else '초과'])
 t+=[table(['환경','비용 승수','U','H 대비 U 감소','H 대비 추가비 및 일반 95% 구간','개별 비용 한도'],rr),
 '비용·스트레스·그래프·조회 등 추가 성분 표의 일반 구간은 2,000회의 짝지은 패널 재표집을 썼다. 이 승수는 요금 순서에 더해 예상 공급 할당량에 작용한다. 종합 선택 규칙을 새로 정하지 않은 시험값에서 사후 최선의 승수를 골라 사전 통과로 보고할 수 없다.']
 zz=cc[(cc.family=='S')].sort_values('gain_kWh');rs=[]
 for q in zz.itertuples():rs.append([q.condition,ci(q.gain_kWh,q.gain_kWh_lo,q.gain_kWh_hi),ci(q.extra_USD,q.extra_USD_lo,q.extra_USD_hi,4)])
 t+=[table(['설비·계측·수요 환경','FULL의 frozen4 대비 U 감소','추가 비용'],rs),
 '응답의 4초·14초 상승, 다시 켜지는 차량, 부드러운 응답, 피크 요금, 급전 용량, 위상 집중, 계량 결측·잡음, 조기 출차·수요 증가, 늦은 조회와 결합 스트레스를 그대로 기록했다. 결측의 60초 부분은 5분 평균으로 표현했다. 표준 대규모 공통 엔진과 공개 원 코드의 결측·잡음 난수는 차이가 있어 해당 원 코드 스트레스는 별도 패널 결과로만 읽어야 한다.']
 t+=['## 6. 관측된 접속 기록으로 재생한 두 시설',
 'Caltech 290세션/13일, JPL 393세션/12일로 2021년 9월 1~13일의 새 접속을 재생했다. 시각이 유효한 요청은 각각 270·364세션이었다. 최초 신고 후 수정은 24·61건으로 실제 modifiedAt 이후에 반영했다. 시설 전체를 연속 재생해 자정을 넘긴 차량도 같은 자원 위에서 경쟁했다. 공개 배선과 지점이 연결된 차량은 226/290 및 393/393이었다. 그 외 배선과 실제 차량 수용전류·설비 총량은 가정했다.']
 sr=[]
 for env in ('Caltech_legacy','JPL_legacy'):
    for target in ('declared_timestamped','delivered_proxy'):
        for arm in ('frozen4','sLLFgrid','ASAQC','P0T','FULL','FULLsite'):
            z=getq(sites,env=env,target=target,arm=arm);sr.append([env.split('_')[0],'신고' if target=='declared_timestamped' else '과거 공급',arm,int(z.sessions),fn(z.unmet),fn(z.gain_vs_frozen),fn(z.cost_vs_frozen,4)])
 t+=[table(['시설','목표 에너지','재생 정책','세션','U','frozen4 대비 U 감소','추가비'],sr),
 f'시설 원 코드 비교에서 혼잡 슬롯의 공개 최적화 호출은 {int(rd("site_native_qc_solves.csv").source_solves.sum()):,}회였고 한 대만 활성인 슬롯의 해석해 적용은 {int(rd("site_native_qc_solves.csv").analytical_singletons.sum()):,}회였다. 과거 공급량은 모의 차량의 총 수용량 상한으로도 사용했다. 그래서 과거 공급을 넘는 실제 추가 수요 충족을 입증할 수 없다. 두 목표는 한 물리 궤적을 다르게 채점했다. 3주 표본이므로 시설별 효과의 주 단위 불확실성이 크다. 이 시설용 FULL은 선형 국소 점수와 이전 조회 가정을 쓰는 이식본이다. ASAQC는 여러 차량이 경쟁할 때 원 코드를, 한 대만 있을 때 같은 첫 지시의 해석해를 써서 8A 격자에 투영했다. 이전 이식본의 궤적도 보존했다. 두 방법 모두 같은 공개 접속 시각에서 모의한 운영 결과다.']
 t+=['## 7. 재현, 정확해, 처리시간']
 oras=rd('oracle_instances.csv').groupby('id').objective.mean();t.append(table(['소형 문제','연속·완전정보 하한','정수·완전정보','비예견 온라인 최적','M 근사','T 국소수정'],[[dom,*[fn(oras['O.'+dom+'.'+x]) for x in ('relax','fullInfo','onlineExact','M','T')]] for dom in ['singleLimit','phaseInteger']]))
 t+=[f'각 물리 제약 유형에서 독립 소형 사례 60개를 다섯 정책에 공통 적용했다. 별도 3차량·72슬롯·32공동시나리오 정수계획 스냅샷 {len(quant)}개는 모두 해를 얻었다. 인증된 최대 상대갭은 {fn(100*quant.relative_gap.max(),3)}%였다. 이 스냅샷은 가능 8A 공급을 피해 기준으로 둔다. 추가로 두 환경의 사전 지정 합성일 네 개에서 네 번째 도착 후 연속 4슬롯을 P0·P1으로 각각 재계획했다. 전체 차량군에서 각 시점 활성 차량은 {rolling.active_EV.min()}~{rolling.active_EV.max()}명이었다. H 정책을 각 공동시나리오 안에서 실제로 실행해 서비스를 기준으로 삼고 32회의 정수 문제를 풀었다. {int(rolling.feasible.sum())}회 실행가능 해, {int((rolling.solver_status==0).sum())}회 허용오차 내 종료, {int((rolling.solver_status==1).sum())}회 시간 한도 종료였다. 최대 상대갭은 {fn(100*rolling.relative_gap.max(),2)}%였다. 이 결과로 하루 전체의 정확한 확률계획 성능을 추정할 수 없다.',
 '주 차량군에서는 공동 훈련일 32개를 뽑아 수요·체류·수용량의 시나리오별 요약을 예상 서비스 할당량에 넣었다. 포트당 현재 명령·최근 계량·후보 명령의 8A 격자와 정형화된 과거 이력을 썼다. 이는 32개 세계의 모든 차량·시간 행동과 H 피해를 동시에 최적화하는 등록 목적의 근사다. P0·P1의 예측기 효과 역시 이 인터페이스를 전제로 한다. 그 차이가 어떤 최적화 방식을 채택해도 그대로 유지된다는 근거는 없다.',
 '보관된 131,072세션 물리 재생, 363사건 예측 배열, 펄스, 조회를 다시 계산했다. 이전 커널과 새 커널의 1,536조건에서 최대 절대 차이는 0이었다. 이전 4·6시간 요금 혼합의 원 난수에서 여섯 구성 정책을 다시 계산했고 정상과 스트레스의 저장 결과와 최대 차이는 0이었다. 이전 262,144세션의 H 대비 개선 0.1324·0.1329kWh는 보존했으며 동일 시드·행동 기록 전체를 확보하지 못했다. 새 독립 시험의 frozen4 개선은 정상 '+fn(h0.mean_unmet-b('normal','frozen4').mean_unmet,4)+', 스트레스 '+fn(h1.mean_unmet-b('stress','frozen4').mean_unmet,4)+'kWh였다.',
 '개발 단계에서 과거 재배분 시작시점 분포를 다시 확인해 5분 슬롯 108~156 균일 배분으로 복원한 후 시험 크기를 고정했다. 초기 개발 파일에 있던 시작값 대신 모든 운영 점수기가 같은 독립 생성 함수를 호출했다. 기존 검산 전의 개발 표본 수 계산과 최종 잠금 파일을 모두 보존했다. 이전 및 최종 예측기 표를 쓰는 주요 7정책에서 무작위 16개 완전 패널/환경을 재계산한 최대 U 차이는 '+fn(rd('model_version_parity.csv').unmet_diff.max(),8)+'kWh/세션이었다.']
 lr=[]
 for k in ('H0735','P0M','P1T','FULLintegrated'):
    for r in (0,1):
        q=getq(lat,arm=k,regime=r);lr.append([('정상','스트레스')[r],k,int(q.replans),fn(q.p50_us,1),fn(q.p95_us,1),fn(q.p99_us,1)])
 t+=[table(['환경','정책','다시 계획한 슬롯','p50 (µs)','p95 (µs)','p99 (µs)'],lr),
 '시간은 독립 48일/환경에서 계측한 로컬 C++ 결정 커널의 벽시계 시간이다. 저장된 전류표·그래프 가중치를 사용했다. 공개 솔버, 네트워크 왕복, 배터리 응답, 현장 시스템 지연은 포함하지 않는다. 대규모 피더·위상 발행 제약과 에너지 항등식을 실행 중 검사했고 대장에 보고한 환경에서 발행 위반은 0이었다. 모든 원형의 연속 원제안 위반율까지 인증한 값은 아니다.']
 t+=['## 8. 결과를 본 뒤 실제로 시험한 개선안',
 '부스팅 잔차 예측기를 P2로 붙이고 다른 상태, 지시 표, 24초 뒤의 물리식 꼬리, 운영 규칙은 P1과 같게 뒀다. 공동 조회의 예상 이득이 양수일 때만 읽는 규칙과 개발 자료에서 문턱값을 고르는 규칙도 구현했다. 이 네 추가 정책은 원래 487개에 포함되지 않는다. 기존 시험 결과를 본 뒤 선택했기 때문에 수치는 탐색적이다.']
 er=rd('exploratory_results.csv');rs=[]
 for q in er.itertuples():rs.append([tags[q.regime],q.candidate,q.reference,ci(q.gain,q.lo,q.hi,4),fn(q.extra_cost,4),fn(q.query_per_panel,2) if pd.notna(q.query_per_panel) else '해당 없음'])
 t +=[table(['환경','추가 정책','고정 대조','U 개선 및 95% 구간','추가비','패널당 조회'],rs),
 '잔차 부스팅은 LSTM 대비 운영 미충전량을 두 환경에서 약 0.003kWh/세션 줄였지만 물리식을 쓴 대조보다 0.029~0.034kWh 더 남겼다. 조회 보류 문턱을 개발 자료로 고르자 정상에서는 시험 중 모든 조회를 보류해 미조회와 같았다. 스트레스에서는 패널당 평균 3.52회 조회해 미조회 대비 약 0.0019kWh/세션 개선했다.',
 'PHT와 ABC의 알고리즘 기여를 주장할 때는 같은 미래에서 관찰한 차량별 수혜·피해, 같은 검토 예산, 직접 순이득 모델을 함께 보아야 한다. 현재 표본에서는 검토 기회를 늘린 효과가 두 헤드로 분리한 효과보다 컸다. 실제 배선 간선을 쓴 이득은 나타나지 않았다. 공개 원 코드와 동작이 달라지는 이식, 취약한 현장 구간 보정, 고정 예산을 채우기 위해 가치가 낮은 기록까지 읽는 규칙은 후속 설계에서 수정할 부분이다. 단순 부스팅의 전류 예측 우위가 하루의 공급 증가로 이어지는지는 위 탐색 비교와 별도의 미노출 기간에서 평가해야 한다.']
 t+=['## 9. 등록 조건별 실행 범위']
 labels={'R':'기존 결과 재현','K':'공개 원형 검산','F':'현장 전류 예측','B':'운영 주 비교','A':'재배분 성분 분해','E':'전류 구간 보정','G':'설비 그래프·복원','P':'지연 식별 펄스','V':'두 차량 기록 조회','Q':'차량군 기록 조회','S':'설비·정보 스트레스','C':'비용 승수','O':'정확해·하한','T':'시설 달력 재생','I':'전향 현장 교차시험'}
 tr=[]
 for g,v0 in labels.items():
    sub=l[l.family==g].status.value_counts();tr.append([g,v0,int(sub.sum()),sub.get('matched_execution',0),sub.get('limited_execution',0),int(sub.sum()-sub.get('limited_execution',0)-sub.get('matched_execution',0))])
 t +=[table(['군','질문','등록 조건','등록 범위 일치','제약이 있는 실행','수치 재실행 없음'],tr),
 '등록한 487개는 방법과 환경의 조합이다. 같은 실험군 안에서 같은 arm의 여러 환경을 한 번만 세면 151개 방법·설정이고, 이 중 148개에서 한 환경 이상 실행값을 얻었다. 다른 실험군에서 재사용한 베이스라인은 이 정의에서 각 군에 한 번씩 들어간다. 사후 추가 정책 4종은 이 수에 넣지 않았다. 대장의 n은 행마다 단위가 다르다. 모의 패널, 예측 세션, 소형 사례, 시설 날짜, 현장 무작위 블록을 합산하지 않는다. 모든 실행 수치는 측정·계산 산출물이다. 새 실험 없이 기존 결과만 보존한 행과 적격 데이터가 없는 행에는 새 성능 수치를 입력하지 않았다.',
 '## 자료와 재현 기록',
 '현장 시계열과 기존 논문의 수치는 출처 및 실험 범위가 다르다. 여기에서 보고한 세션당 U, 짝비교 및 예측 오차는 첨부한 코드의 이번 실행 출력에서 계산했다. 공개 포털·패키지의 원천과 고정 버전은 다음과 같다.',
 '[ACN-Data 연구 포털](https://ev.caltech.edu/dataset.html) · [고정 공개 파형](https://github.com/tongxin-li/ACN-Data-Static/tree/abb7cf15cc7108913e965d4375cc7270d532b65f) · [NREL 캠퍼스 자료의 수록 기간](https://data.nlr.gov/submissions/182)',
 '[ACN-Portal](https://github.com/zach401/acnportal/tree/14e723b11339e56ca3afd2bf4969f9e4bc8c2623) · [Adaptive Charging 알고리즘](https://github.com/caltech-netlab/adacharge/tree/b7d5fddb25e842333fc2b404d32dd3477ca47297) · [공개 예제](https://github.com/caltech-netlab/acnportal-experiments/tree/593f5dcbc50544fbdb6d1988e15e935877ae4b26) · [SustainGym](https://github.com/chrisyeh96/sustaingym/tree/eac2a4d5ce4ccf44b13c290edac72532c68e30f5) · [온라인 sLLF 원문](https://arxiv.org/abs/2102.08610)',
 '실행 대장의 source는 증거 묶음 안 twin_exec487/results를 기준으로 한 상대 경로다. 압축파일에는 등록 원본, 입력, 모델별 코드, 환경 버전, 사례 및 패널별 측정값, 두 종류의 공식 대비 표, 추가 분석과 파일 해시가 들어 있다.']
 (F/'TwinResolve_Experimental_Results_KO.md').write_text(par(*t)+'\n')
if __name__=='__main__':main()
