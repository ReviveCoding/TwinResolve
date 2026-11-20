from pathlib import Path
from html import escape
import json
import pandas as pd
import numpy as np
import argparse
def report(out,project,html):
    def read(n):return pd.read_csv(out/(n+'.csv'))
    def fmt(x,k=3,sign=False):return ('+' if sign and x>0 else '')+f'{x:.{k}f}'.replace('-','−')
    def pct(x,k=1):return fmt(100*x,k)+'%'
    def numeric(x):return fmt(x,3,True)
    def table(cols,rows, cls=''):
        return '<table class="'+cls+'"><thead><tr>'+''.join('<th>'+escape(str(c))+'</th>' for c in cols)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in r)+'</tr>' for r in rows)+'</tbody></table>'
    def p(x):return '<p>'+x+'</p>'
    def note(x):return '<p class="note">'+x+'</p>'
    def h(x):return '<h3>'+x+'</h3>'
    def take(df,**kw):
        for name,value in kw.items():df=df[df[name].eq(value)]
        assert len(df)==1,kw
        return df.iloc[0]
    def link(url,txt):return '<a href="'+escape(url,quote=True)+'">'+escape(txt)+'</a>'
    def lib(id):return 'https://chatgpt.com/library?file_id='+id+'&account_id=personal'
    policy={'H0735':'고정 정책 H','costmix':'비용 혼합','frozen4':'기존 4회 재검토','old4h':'기존 4시간','P0M':'물리식 + 6시간 계획','P0T':'물리식 + 국소 재배분','P1T':'LSTM + 국소 재배분','sLLFgrid':'제약형 sLLF','RR':'라운드로빈'}
    kr={'normal':'정상','stress':'스트레스','Office1':'Office 1','Caltech':'Caltech','JPL':'JPL'}
    labels={'all':'전체','morning_light':'오전 10시 전 · 다른 차량 0~1대','peak_short':'16~21시 · 예상 체류 4시간 미만','small_long':'요청 12kWh 미만 · 예상 체류 8시간 이상'}
    v=read('vehicle_slices'); b=read('key_cluster_bootstrap'); di=read('vehicle_distribution'); pdist=read('panel_distribution'); fr=read('policy_pareto'); mech=read('component_slices')
    fp=read('field_error_slices'); xt=read('tree_leaf_cross_baselines'); mix=read('whole_panel_budget_mixture')
    pages=[]
    def add(title,sub,body):pages.append('<section><div class="project">TwinResolve &nbsp; / &nbsp; 충전 제어 성능 진단</div><h1>'+title+'</h1><p class="dek">'+sub+'</p>'+body+'</section>')
    def sr(reg,ref,lev='all'):
        return take(v,regime=reg,reference=ref,dimension='all' if lev=='all' else 'prior_definition',level=lev)
    def ci(x,l,h,k=3):return f'{fmt(x,k,True)} [{fmt(l,k)}, {fmt(h,k)}]'
    txt=h('통합 제어기를 어떤 기준과 비교하는가')
    rows=[]
    for a in ['H0735','old4h','costmix','frozen4','P0M','sLLFgrid']:
        ss=[sr(r,a) for r in ['normal','stress']]
        costs=[take(pdist,regime=r,ref=a,metric='extra_cost') for r in ['normal','stress']]
        rows.append([policy[a],*[numeric(x.gain_kWh) for x in ss],*[fmt(100*x['mean'],2,True) for x in costs]])
    txt+=table(['비교 기준','정상 이득¹','스트레스 이득¹','정상 추가비용²','스트레스 추가비용²'],rows)
    txt+=note('¹ 기준 미충전량에서 FULL 미충전량을 뺀 kWh/세션. 양수면 FULL이 더 공급했다. ² FULL 전력비에서 기준 전력비를 뺀 미국 센트/세션. 양수면 FULL이 더 비쌌다.')
    txt+=h('무엇이 성능 차이를 설명하는가')
    txt+=p('고정 H 대비 평균 미충전량은 정상 2.22%, 스트레스 1.46% 줄었다. 정상 조건에서 비용 95% 상한은 대당 2.85센트로 등록 한도 2센트를 넘었다. 기존 4시간 제어기보다 0.1kWh 넘게 덜 받은 차량은 정상 24.49%, 스트레스 23.76%로 두 환경 모두 상한 18%를 넘었다.')
    txt+=p('오전 저혼잡 차량은 H 대비 이득이 크다. 비용 혼합을 기준으로 바꾸면 정상에서는 같은 그룹의 평균 차이가 거의 사라진다. 반대로 16~21시 도착·짧은 체류 그룹은 H에 지고 비용 혼합에는 이긴다. 세션 구성과 기준 정책을 함께 명시해야 슬라이스 효과를 재현할 수 있다.')
    txt+=p('실제 충전 전류 예측에서는 물리식 잔차 부스팅이 Office 1의 오차를 56.6%, JPL의 오차를 17.4% 줄였다. 두 시설 모두 충전 지시를 낮춘 사건이 이득을 만들었다. 충전 제어에서는 단순한 차량 간 재배분이 일관되게 유효했다.')
    txt+=h('분석 범위')
    txt+=p('최종 실험 대장의 487개 조건 중 451개에 실행값이 있다. 동일 모의 차량 913,792세션을 재구성하여 차량 슬라이스 1,141행, 구성요소 슬라이스 384행을 산출했다. 실제 전류 예측과 공개 충전소 일정 재생은 별도 표본으로 평가했다.')
    txt+=note('2026년 11월 20일 · H@0.735는 요청량과 예상 체류시간을 고정 강도로 보정한다. FULL은 두 시간축 LSTM, 재배분, 시설 그래프, 5분 공급 보정, 과거 기록 선택을 통합한 제어기다.')
    add('어떤 차량에서 충전량이 개선됐나','고정 기준에서는 이득이 있었지만 비용 혼합·물리식 기준과 차량별 손실을 함께 보면 운영 채택 근거는 부족하다.',txt)
    txt=h('이전 연구에서 정한 세 그룹을 최종 정책에 그대로 적용')
    rows=[]
    for lev in labels:
        for reg in ['normal','stress']:
            r=sr(reg,'H0735',lev);vals=[]
            for a in ['H0735','costmix','P0M']:
                vv=sr(reg,a,lev); bb=take(b,regime=reg,reference=a,level=lev);vals.append(ci(vv.gain_kWh,bb.lo,bb.hi))
            rows.append([labels[lev],kr[reg],f'{r.sessions:,}',*vals])
    txt+=table(['도착 시 구분','환경','세션','H 대비','비용 혼합 대비','물리식 대비'],rows,'wide')
    txt+=note('단위는 kWh/세션. 대괄호는 패널 전체를 4,000번 짝지어 재표집한 개별 95% 구간이다. 물리식은 P0M이다. 혼잡도는 동시에 도착한 차량을 포함한 다른 연결 차량 수다. 시간은 도착지 시각이며 21시는 저녁 그룹에서 제외한다.')
    txt+=h('전체 순이득을 만든 그룹')
    txt+=p('오전 저혼잡 그룹은 정상 차량의 24.3%, 스트레스 차량의 24.2%다. 이 그룹은 H 대비 전체 순이득의 41.4%와 70.8%를 각각 설명한다. 그룹과 나머지 차량의 H 대비 평균 이득 차이는 정상 +0.183kWh, 스트레스 +0.329kWh였다.')
    txt+=p('비용 혼합 대비 정상 저녁·단기 차량은 전체의 9.9%이지만 총 순이득의 70.9%를 설명했다. 정상 전체 이득 자체가 0.022kWh로 작아 순이득 기여율은 분모에 민감하다. 세 그룹은 겹칠 수 있어 기여율을 서로 더할 수 없다.')
    txt+=h('이전 5분 재배분 결과와의 관계')
    txt+=p('이전 계측 기반 5분 정책은 다른 22,528세션에서 당시 비용 혼합 대비 오전 저혼잡 그룹을 +0.824/+0.815kWh, 저녁·단기 그룹을 −0.670/−0.674kWh 변화시켰다(정상/스트레스). 최종 FULL의 같은 조건은 위 표와 같다. 정책과 시험 차량군이 함께 바뀌었으므로 어느 변경이 차이를 냈는지 두 실험 간 수치만으로 식별할 수 없다.')
    add('세 가지 도착 조건을 다시 검증했다','오전 저혼잡 그룹에서 H 대비 이득은 재현됐다. 비용 혼합 대비 두 환경에서 재현된 이득은 저녁·짧은 체류 그룹에 있었다.',txt)
    txt='<figure><img src="arrival_congestion.png" alt="정상 및 스트레스의 도착 시각과 혼잡도별 H 및 비용 혼합 대비 미충전 감소"/></figure>'
    txt+=note('행은 도착 시각, 열은 도착 순간 이미 연결된 다른 차량 수다. 숫자는 FULL이 세션당 줄인 미충전량(kWh)이다. 파란색이 FULL 우위, 붉은색이 기준 정책 우위다. 100세션 또는 40패널 미만인 칸에는 세션 수만 표시했다. 네 패널의 색 범위는 같다.')
    txt+=p('정상 오전 10~15시·다른 차량 0~1대에서 H 대비 이득은 +0.347kWh였다. 스트레스 오전 10시 전·4대 이상 그룹에서는 비용 혼합 대비 −0.265kWh였다. 반면 16~21시·0~1대 그룹은 비용 혼합보다 정상 +0.186kWh, 스트레스 +0.181kWh 좋아졌다.')
    txt+=p('21시 이후·다른 차량 4대 이상인 기록은 정상 17세션·10패널, 스트레스 25세션·16패널이다. 드문 그룹의 색 하나가 운영 우선순위를 좌우하지 않도록 지원 표본을 함께 표시했다.')
    add('도착 시간과 혼잡도를 함께 나눠 본 결과','같은 시간대에서도 이미 연결된 차량 수에 따라 정책 간 공급 격차가 달랐다.',txt)
    txt=h('관측 가능한 변수로 찾은 추가 그룹')
    txt+=p('정상 3,212패널 중 1,917패널로 깊이 3의 회귀나무를 학습했다. 도착 시각, 요청량, 예상 체류, 혼잡도, 위상과 정격에서 만든 7개 특징만 사용했다. 정상의 남은 1,295패널과 스트레스 3,927패널에 분기값을 고정해 적용했다.')
    txt+=p('학습 표본에서 비용 혼합 대비 이득이 가장 큰 말단은 5분 격자에서 14시 이후 도착하고, 요청량이 예상 체류 동안 정격으로 공급 가능한 에너지의 약 55~93%인 차량이었다. 가장 손실이 큰 말단은 14시 전 도착, 같은 비율 약 55% 초과, 요청량 약 22.33kWh 초과였다. 반올림 전 분기값은 결과표에 있다.')
    rows=[]
    for lab,tl in [('training_best','학습 시 최대 이득'),('training_worst','학습 시 최대 손실')]:
        for reg in ['normal','stress']:
            z=take(xt,selection=lab,regime=reg,reference='costmix')
            rows.append([tl,kr[reg],f'{z.sessions:,}',pct(z.share),ci(z.gain,z.lo,z.hi),numeric(take(xt,selection=lab,regime=reg,reference='P0M').gain),pct(z.loss_gt_point1)])
    txt+=table(['그룹','평가 표본','세션','비중','비용 혼합 대비 이득','물리식 대비','0.1kWh 초과 손실¹'],rows,'wide')
    txt+=note('¹ 비용 혼합보다 덜 충전된 비율. 최대 이득 그룹의 비용 혼합 대비 개선은 두 표본에서 약 0.5kWh이지만, 물리식 대비로는 두 표본 모두 손실이다. 회귀나무의 비용 혼합 대비 개별 이득 설명력 R²는 정상 0.010, 스트레스 0.012였다.')
    txt+=h('같은 평균 안에서 누가 얻고 누가 잃었나')
    rows=[]
    for reg in ['normal','stress']:
        for a in ['H0735','old4h','costmix']:
            d=take(di,regime=reg,reference=a,level='all');u=sr(reg,a);rows.append([kr[reg],policy[a],pct(u.win_gt_point1),pct(u.loss_gt_point1),fmt(d.p50,2),fmt(d.worst10_mean_gain,2),pct(d['loss_gt_1'])])
    txt+=table(['환경','기준','0.1kWh 초과 이득','0.1kWh 초과 손실','중앙값','최악 10% 평균','1kWh 초과 손실'],rows,'wide')
    txt+=note('중앙값과 꼬리는 전체 차량의 짝지은 이득(kWh) 분포다. 최악 10%는 가장 불리한 10% 차량의 평균이며, 패널마다 10%를 뽑아 평균하는 기존 대장의 지표와 모집단이 다르다. 차량이 같은 전력망을 공유하므로 해당 차량에만 정책을 적용했을 때의 효과는 별도 재생이 필요하다.')
    txt+=p('기존 4시간 정책을 기준으로 0.1kWh 초과 손실 건수의 정상 78.3%, 스트레스 75.5%는 요청량이 정격·예상 체류 기준 공급 가능량의 절반 미만인 차량에서 발생했다. 이 그룹 자체의 손실률은 각각 27.8%, 25.9%다. 손실 건수의 비중과 개별 차량의 손실 확률은 분모가 다르다.')
    add('좋은 그룹에서도 개별 손실은 남았다','비용 혼합 대비 약 0.5kWh 이득인 그룹을 독립 패널에서 재확인했다. 그 그룹에서도 약 19%는 0.1kWh 넘게 덜 충전됐다.',txt)
    txt=h('나머지 조건을 맞추고 하나씩 변경한 효과')
    comp=[('P0M','P0T','물리식 고정 · 국소 재배분 추가'),('P1M','P1T','LSTM 고정 · 국소 재배분 추가'),('P0M','P1M','같은 6시간 계획 · 물리식에서 LSTM으로'),('A_pht_pairedABC_1','A_pht_pairedABC_4','PHT·ABC 고정 · 검토 1회에서 4회로'),('A_wall_pairedABC_4','A_pht_pairedABC_4','ABC 고정 · 경과시간에서 PHT로'),('A_pht_direct_4','A_pht_pairedABC_4','PHT 고정 · 순이득에서 이득·피해 분리로'),('P1T','FULLintegrated','P1T에 그래프·5분 보정·조회 묶음 추가')]
    rows=[]
    for a,c,lab in comp:
        z=[take(mech,regime=r,reference=a,candidate=c,dimension='all',level='all') for r in ['normal','stress']];rows.append([lab,*[ci(x.gain_kWh*1000,x.gain_lo*1000,x.gain_hi*1000,2) for x in z]])
    txt+=table(['변경','정상 미충전 감소, Wh/세션 [95%]','스트레스 미충전 감소, Wh/세션 [95%]'],rows)
    txt+=p('물리식을 고정했을 때 재배분 이득은 정상 오전 저혼잡 +16.17Wh, 저녁·단기 +0.42Wh였다. 같은 변경의 효과가 작동할 여유가 있는 조건에 집중됐다. 묶음 추가의 전체 효과는 정상 −5.55Wh, 스트레스 −6.12Wh로 개별 구성요소마다 이 값을 귀속할 수는 없다.')
    txt+=h('스트레스에서 평균 이득이 줄어든 이유')
    txt+=p('H 대비 이득은 스트레스에서 정상보다 0.0676kWh 줄었다. 도착 시간대와 도착 시 연결 차량 수를 교차한 15개 집단으로 분해하면 구성비 변화는 −0.0002kWh, 같은 집단 안에서 이득이 달라진 몫은 −0.0674kWh였다. 이 변수들만으로 구분한 회계 분해이며 물리적 원인을 확정하는 수치는 아니다.')
    txt+=p('기본 두 환경과 교란 16조건을 합친 18개에서 FULL은 모두 H보다 미충전량이 적었고 모두 P0M과 P0T보다 많았다. 정상에서 급전 용량을 낮추면 H 대비 이득은 0.197에서 0.149kWh로 줄었고, 계측 잡음에서는 0.178kWh였다. 가격과 용량을 함께 바꾸면 이득 0.163kWh, 추가 전력비 0.8센트였다.')
    txt+=note('차량별 차이를 패널 안에서 보존했다. 1kWh는 1,000Wh다. 각 구성요소 효과를 더하면 전체 효과가 된다고 가정하지 않았다. 전체 모의 규모의 32시나리오 계획에는 요약 근사가 들어간다.')
    add('재배분은 효과가 있었고 PHT·ABC의 순증분은 작았다','검토 기회를 늘린 효과가 시간 표현이나 이득·피해 분리만 바꾼 효과보다 컸다.',txt)
    txt=h('같은 비용 기준에서 선택이 달라지는가')
    txt+=p('주 비교 20개 고정 정책에서 H 대비 세션당 추가 2센트 이하인 정책은 정상 11개, 스트레스 15개였다(비용 점추정치). 두 환경 모두 이 집합에서 평균 미충전량이 가장 작은 정책은 비용 혼합이었다. 정상 FULL은 비용과 미충전량의 파레토 경계에 있었지만, 스트레스에서는 비용 혼합과 요금 반영 6시간 계획이 두 지표 모두 앞섰다.')
    txt+=p('미충전 1kWh를 줄이는 가치를 달러로 환산한 손익분기점은 FULL 대 H에서 정상 $0.138, 스트레스 $0.104였다. 실제 고객의 지불의사는 관측되지 않았다. 정상에서 FULL이 비용 혼합을 앞서려면 같은 가치가 약 $0.946/kWh를 넘어야 한다.')
    txt+=h('단순 혼합도 이기는지 별도 패널에서 비교')
    txt+=p('각 환경 60%의 패널에서 기존 정책 19종 중 두 정책과 확률 하나를 선택했다. 두 환경의 비용 제약을 동시에 만족하며 평균 미충전량이 가장 작은 조합을 골랐다. 패널 전체에 하나의 정책을 추첨한다고 가정해 남은 정상 1,285패널·스트레스 1,571패널에서 확률 가중 기대값을 계산했다.')
    rows=[]
    for target in ['H_plus_0.020','H_plus_0.015','match_FULL']:
        for reg in ['normal','stress']:
            g=take(mix,design_budget=target,regime=reg,reference='H0735');cf=take(mix,design_budget=target,regime=reg,reference='FULLintegrated')
            if target=='H_plus_0.020':l='H + 2.0¢'
            elif target=='H_plus_0.015':l='H + 1.5¢'
            else:l='FULL 비용 이내'
            rr=g.probability_B if g.policy_B=='RR' else 1-g.probability_B
            rows.append([l,kr[reg],pct(rr,2),numeric(cf.gain),fmt(100*g.cost_difference,2),fmt(100*g.cost_hi,2),pct(g.expected_harm_rate_vs_old4h,2)])
    txt+=table(['설계 비용 목표','환경','라운드로빈 비중','FULL 대비 이득¹','H 대비 비용 ¢','비용 95% 상한 ¢','피해율²'],rows,'wide')
    txt+=note('¹ kWh/세션. ² 기존 4시간 정책보다 0.1kWh 넘게 덜 받은 비율의 정책 추첨 기대값. 두 H 예산의 나머지 정책은 비용 혼합이며 FULL 비용 목표의 나머지는 uniformJoint다. 혼합 선택은 사후 탐색으로 원래 등록된 487개 조건과 별도다.')
    txt+=p('1.5센트 목표로 선택한 라운드로빈 9.36% 혼합은 추가비용의 95% 상한이 두 환경에서 2센트 아래였고, FULL보다 미충전량도 정상 0.092kWh, 스트레스 0.141kWh 적었다. 그 경우에도 피해율은 21.78%와 21.45%로 18%를 넘었다. 이 연구에서 비용과 평균 공급량을 동시에 개선하는 것보다 까다로운 조건은 차량별 손실이었다.')
    add('전력비와 개별 차량 보호를 함께 평가했다','비용 상한 안에서 FULL보다 많이 공급하는 대안이 있었다. 그 대안도 기존 4시간 정책 대비 개별 손실 기준을 넘었다.',txt)
    txt=h('물리식과 같은 실제 사건에서 비교한 전류 예측')
    rows=[]
    for s in ['Office1','JPL','Caltech']:
        z=take(fp,site=s,slice='all',model='treeRes')
        rows.append([kr[s],f'{z.sessions:,} / {z.weeks}',*[fmt(take(fp,site=s,slice='all',model=m).session_MAE) for m in ['physical','tree','lstmDualABC','treeRes']],ci(z.gain_vs_physical_A,z.gain_lo,z.gain_hi)])
    txt+=table(['시설','세션 / 주','물리식','직접 부스팅','PHT·ABC LSTM','잔차 부스팅','물리식 대비 감소 [95%]'],rows,'wide')
    txt+=note('모두 A 단위다. 같은 세션 내 지시 변경 사건과 4·12·24초의 절대오차를 평균한 뒤 세션에 같은 가중치를 줬다. 95% 구간은 시설별 동일 주를 함께 재표집한 값이다.')
    txt+=h('충전 지시 방향에 따른 잔차 부스팅의 역할')
    dr=read('field_direction_contribution');switch=read('field_direction_switch')
    rows=[]
    for s in ['Office1','JPL','Caltech']:
        x=take(fp,site=s,model='treeRes',slice='rising');y=take(fp,site=s,model='treeRes',slice='falling');c=[take(dr,site=s,direction=l) for l in ['rising','falling']]
        rows.append([kr[s],f'{x.events:,} / {y.events:,}',numeric(x.gain_vs_physical_A),numeric(y.gain_vs_physical_A),numeric(c[0].contribution_to_total_gain_A),numeric(c[1].contribution_to_total_gain_A)])
    txt+=table(['시설','상향 / 하향 사건','상향 그룹 이득','하향 그룹 이득','전체 중 상향 기여','전체 중 하향 기여'],rows,'wide')
    txt+=p('Office 1의 전체 2.099A 이득은 상향 −0.027A와 하향 +2.126A의 합이다. JPL의 0.342A도 상향 −0.081A와 하향 +0.423A의 합이다. 그룹 내 MAE는 그 그룹에 속한 세션만 사용했다. 오른쪽 두 열은 각 세션의 원래 사건 분모를 유지해 정확히 합산된다.')
    txt+=p('상향에는 물리식, 하향에는 잔차 부스팅을 쓰는 규칙을 사후 재채점했다. JPL은 항상 잔차 부스팅을 쓸 때보다 MAE가 0.081A 개선됐다(95% 0.046~0.113). Office 1의 0.027A 차이는 구간에 0이 들어갔고 Caltech은 0.398A 악화됐다. 외부 시설 전체에 동일한 규칙을 적용할 근거는 아직 약하다.')
    txt+=h('평균, 꼬리오차, 시간 안정성')
    txt+=p('Office 1에서 잔차 부스팅은 85주 중 80주, JPL에서는 25주 중 23주에 물리식보다 평균 오차가 낮았다. Office 1의 세션별 승률은 51.1%였고 세션 MAE의 90분위는 3.53A였다. 일부 큰 오차의 감소가 평균 이득에 기여했다. 주 하나씩 제외해도 평균 이득 범위는 Office 1 1.982~2.147A, JPL 0.299~0.361A였다.')
    add('실측 전류 예측의 개선은 하향 지시에 집중됐다','잔차 부스팅은 외부 Office 1과 JPL에서 직접 부스팅보다도 각각 0.340A, 0.072A 오차가 작았다.',txt)
    txt=h('데이터 선별과 예측 구간')
    txt+=p('공개 파형 1,624개 중 변경 전후 지시·전류·시간 간격 요건을 만족하는 사건이 있었던 기록은 Caltech 79/392, Office 1 698/854, JPL 310/378개다. Caltech 중 시험용은 9세션·4주이며 학습은 65세션·311사건이다. Office 1 데이터는 학습·보정에서 제외했다. JPL은 기존 프로젝트가 접한 시설의 별도 파형이다.')
    txt+=p('앞선 지시와 실제 전류가 4A 이상 벌어진 경우, 잔차 부스팅은 물리식보다 Office 1에서 0.146A, JPL에서 0.243A 오차가 컸다. 지시 변화량 분포의 학습 대비 KS 거리는 각각 0.273, 0.303이었다. 이는 입력 분포 차이의 크기이며 성능 저하 원인의 증명은 아니다.')
    txt+=p('90% 예측구간의 잔차 부스팅 실제 피복률은 Office 1 97.2%, JPL 97.8%였고 평균 폭은 15.42A였다. 지시가 유지되어 5분 공급을 확인할 수 있었던 사건은 각각 2,111개, 1,751개다. 5분 적분오차는 Office 1에서 0.259→0.238Ah, JPL에서 0.148→0.139Ah였다. 모의 제어에 부스팅을 넣으면 LSTM 대비 이득은 약 0.003kWh/세션에 그쳤다.')
    txt+=h('공개 제어기 원 코드 및 충전소 일정 재생')
    pub=read('public_code_paired_days'); rows=[]
    for a in ['ASAQC','ASAPM','sustainMPC']:
        z=[take(pub,regime=r,ref=a) for r in ['normal','stress']];rows.append([a,numeric(z[0].mean_gain),pct(z[0].day_win_rate),numeric(z[1].mean_gain),pct(z[1].day_win_rate)])
    txt+=table(['원 코드 대조군','정상 FULL 이득','정상 일 승률','스트레스 FULL 이득','스트레스 일 승률'],rows)
    txt+=note('단위 kWh/세션. 각 환경에서 독립 패널 48개마다 하루씩 같은 차량과 같은 날을 비교했다. ASAQC는 이른 충전에, ASAPM은 에너지와 전력비를 포함한 수익 목표에 가중치를 둔다.')
    txt+=p('실제 접속·신고 시각을 사용한 별도 재생에서 FULL의 시설 이식본은 신고 수요 기준으로 기존 4회 재검토보다 Caltech +0.031kWh(270세션), JPL +0.037kWh(364세션)였다. 주 단위 구간은 각각 −0.065~0.044와 −0.027~0.106이다. 두 시설 모두 관측 주가 3개뿐이며 정책별 공급량은 모형이 계산했다.')
    txt+=p('이전 5분 정책의 Boulder 22,993세션 재생도 반응 지연을 관측값에서 표집하면 당시 비용 혼합 대비 +0.112kWh였고, 10분 지연을 적용하면 −0.301kWh였다. 실제 시간표가 있어도 대체 정책의 이득은 충전 반응 가정에 민감하다.')
    add('현장 전류 측정과 현장 일정 재생은 답하는 질문이 다르다','전류 예측은 실제 계측과 비교했다. 대체 제어기를 운영했을 때의 실제 충전량은 전향적 현장시험으로 확인해야 한다.',txt)
    txt=h('판단에 필요한 검산')
    txt+=p('같은 차량과 같은 미래를 맞춘 정상 3,212패널과 스트레스 3,927패널을 사용했다. 패널당 8가지 사례, 사례당 2미래일, 일당 8차량이다. 정책별 원 코드를 재생해 차량별 미충전량으로 환산했고, 주요 여섯 기준과 FULL 사이 패널 평균 차이의 기존 대장 대비 최대 오차는 0.0000032kWh 미만이었다.')
    txt+=p('충족은 미충전량 0.5kWh 이하로 정의했다. H 대비 미충족에서 충족으로 바뀐 비율은 정상 3.03%, 스트레스 3.91%였고, 반대 전환은 1.98%, 2.18%였다. FULL은 H 대비 평균 일일 피크를 0.185/0.156kW 높였다. 커널 재계획 99분위 시간은 정상 27.4μs, 스트레스 33.0μs였고, 원 대장이 검사한 발행 제약 위반은 0건이었다. 현장 시스템의 왕복 지연은 측정 대상에서 제외됐다.')
    txt+=h('통계 해석과 적용 범위')
    txt+=p('전체 및 핵심 세 그룹은 패널 부트스트랩을 사용했다. 나머지 슬라이스는 동일 패널이 여러 그룹에 기여하는 공분산을 반영한 비율 추정량의 군집 표준오차를 사용했다. 집단과 나머지의 이득 차이에 대한 1,106개 검정에 Holm 보정을 적용했고, 구성요소 비교는 별도 368개 검정군으로 보정했다. 일반 신뢰구간은 개별 95% 구간이다. 모수가 매우 큰 합성 표본에서는 작은 차이도 유의할 수 있다.')
    txt+=p('슬라이스 회귀나무와 확률 혼합은 전체 결과를 본 뒤 새로 수행한 탐색이다. 정해진 하위 절단값은 별도 패널에서 점검했으나 기존 시험 자료의 재분할이다. 실제 체류·실제 수요·응답 지연은 사후 진단 변수다. 차종·사용자 인구통계·차량별 전력비가 없어 이 속성에 따른 공정성이나 개별 수익을 추정하지 않았다.')
    txt+=p('현장 우선 확인 항목은 하향 지시에서 잔차 부스팅의 이득이 새 기간·시설에서도 유지되는지, 보호 기준을 반영해 재배분했을 때 같은 비용에서 평균 공급 증가와 차량별 피해율 18% 이하를 함께 달성하는지다. 공유 전력망의 간섭을 보존하려면 시설·시간 블록 단위 비교가 적합하다.')
    txt+=h('근거와 상세 수치')
    refs=[(lib('libfile_fde3_f-9246fde6acb081918a322c2f4c22060d_ff6a3d996f2c8191b0fad313f27925d8'),'최종 실험 보고서'),(lib('libfile_fde3_f-efb006babc0c819187967eecb71eeb57_ff6a3d996f2c8191b0fad313f27925d8'),'487개 실행 대장'),(lib('libfile_fde3_f-2642765f4a408191bdb46cbb6e546c12_ff6a3d996f2c8191b0fad313f27925d8'),'최종 원자료·코드'),(lib('libfile_fde3_f-2d14b7028bdc8191aca580ca4d07d0d7_ff6a3d996f2c8191b0fad313f27925d8'),'이전 5분 정책 슬라이스')]
    txt+=p(' · '.join(link(u,l) for u,l in refs))
    txt+=note('현장 데이터와 통계 방법 출처. '+' · '.join(link(u,l) for u,l in [('https://ev.caltech.edu/dataset','Caltech ACN-Data'),('https://www.econ.ucdavis.edu/faculty/cameron/research/Cameron_Miller_JHR_2014_July_09.pdf','Cameron · Miller의 군집 추론'),('https://www.ime.usp.br/~abe/lista/pdf4R8xPVzCnX.pdf','Holm의 다중검정 보정')])+'.')
    txt+=note('동봉 ZIP의 README_KO와 결과표에서 각 그룹의 수, 정확한 분기값, 기준별 효과·구간, 사후 여부, 재현 순서를 확인할 수 있다. 487개 중 123개는 등록 범위와 일치했고 328개는 범위에 제한이 있었다. 나머지 36개에는 새 실행값이 없다.')
    add('검산과 현장 적용의 범위','차량의 손실은 7,139개 독립 모의 패널에서 재구성했다. 현장 원자료의 반복 사건은 주 단위로 묶어 불확실성을 계산했다.',txt)
    style="""
@page{size:A4;margin:13mm 15mm 14mm}
body{margin:0;color:#172f38;font-family:'Noto Sans CJK KR',sans-serif;font-size:10pt;line-height:1.54;word-break:keep-all}
section{break-before:page;position:relative}section:first-child{break-before:auto}
.project{font-size:8.8pt;color:#007c76;letter-spacing:.04em;font-weight:650;border-bottom:1.4pt solid #187572;padding-bottom:2mm;margin-bottom:4mm}
h1{font-size:21pt;line-height:1.31;color:#143845;letter-spacing:-.055em;margin:0 0 2.1mm}
.dek{font-size:11pt;line-height:1.5;color:#325465;margin:0 0 4.2mm;font-weight:500}
h3{font-size:12.4pt;color:#14554e;margin:3.5mm 0 1.3mm;line-height:1.33;letter-spacing:-.035em}
p{margin:1.5mm 0}table{border-collapse:collapse;width:100%;font-size:8.6pt;line-height:1.4;margin:1.7mm 0 2mm;font-variant-numeric:tabular-nums;break-inside:avoid}
th{background:#e0eeeb;color:#154b48;font-weight:650;border-top:.8pt solid #799d99;border-bottom:.65pt solid #9db9b4}
td{border-bottom:.4pt solid #cedbd9}td,th{text-align:right;vertical-align:middle;padding:1.45mm 1.4mm}td:first-child,th:first-child{text-align:left}tbody tr:nth-child(even){background:#f6f9f8}
table.wide{font-size:7.7pt}table.wide td,table.wide th{padding:1.25mm 1mm}
.note{font-size:8.35pt;color:#4f646b;line-height:1.48;margin:1.3mm 0 2.5mm}a{color:#006f68;text-decoration:underline}*{box-sizing:border-box;-webkit-print-color-adjust:exact}
"""
    html.write_text('<!doctype html><html lang="ko"><meta charset=utf-8><title>TwinResolve 충전 제어 성능 진단</title><style>'+style+'</style><main>'+''.join(pages)+'</main></html>')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,required=True);a.add_argument('--project',type=Path,required=True);a.add_argument('--html',type=Path,required=True);z=a.parse_args();report(z.out,z.project,z.html)
