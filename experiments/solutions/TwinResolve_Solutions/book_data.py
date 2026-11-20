"""Build typed table inputs for the workbook; the evidence archive also contains unfiltered CSVs."""
import json
import numpy as np
import pandas as pd
import kernel as k

def run():
    d=k.DATA;rk=json.loads((d/"revision/lock.json").read_text());primary=rk["chosen"]["primary"]
    cases=pd.read_csv(d/"revision/effects.csv");dec=pd.read_csv(d/"revision/decisions.csv")
    names={primary:"비용 여유를 둔 최종 정책",rk["chosen"]["conditional_blend"]:"사례별 선택기와 6시간 기준 혼합",
           rk["chosen"]["fixed_blend"]:"첫 정책과 4시간 요금 기준 혼합"}
    baselines={"v2|n4":"4시간 v2","matched|n4":"동일 정보 공동 4시간","uniform|n4":"균등 공동 4시간","v2|n6":"6시간 중립 v2",
               "v2|h6q6":"직전 6시간 요금 정책","training_fixed_mix":"첫 비용 제약 정책"}
    titles={"split":"평가 표본","method":"방법","evaluation":"배정 방식","reference":"비교 대상","gain":"부족량 감소 kWh",
            "lo":"감소량 95% 하한","hi":"감소량 95% 상한","extra_cost":"추가비용 $","cost_hi":"비용 95% 상한","service_pp":"충족률 변화 %p",
            "harm_pct":"손해 차량 %","site":"사이트","target":"수요 기준","lag":"지연 가정","candidate":"후보","anchor":"충전 규칙",
            "budget":"조회 수","replies_per_panel":"평균 응답 수","model":"모델","n":"유보 세션","landmark":"결정 시점 분","delay":"신고 지연 분","brier":"Brier",
            "available":"신고 가용 비율","period":"관측 기간","events":"지시 사건","sessions":"세션","detected":"반응 관측","median_s":"반응 중앙값 초",
            "p90_s":"반응 90분위 초","sample_gap_s":"인접 표본 간격 초","minutes_correct":"출차시간 정확률","wh_correct":"요구량 정확률","exact":"두 필드 정확률",
            "schedule":"충전 규칙","forecast":"입력 처리","weeks":"달력 주","days":"충전일","unmet":"후보 부족량","base_unmet":"기준 부족량",
            "name":"방법","original":"기존 세 기준 통과","all_pass":"추가 기준 포함 통과","weakest_gain":"세 기준 최소 이득","max_cost_upper":"최대 비용 상한",
            "service_lower_pp":"충족률 변화 하한 %p","harm_upper_pct":"손해 차량 상한 %","strong_lower":"강한 기준 최소 하한"}
    tabs=[]
    def add(name,title,src,df,cols,custom=False):
        table=df.loc[:,cols].copy()
        if "split" in table:table["split"]=table["split"].replace({"confirmation":"일반 확증","stress":"스트레스","development":"개발","holdout":"유보"})
        if "evaluation" in table:table["evaluation"]=table["evaluation"].replace({"expected":"배정 기대값","sampled24":"무작위 배정 24회"})
        out=json.loads(table.to_json(orient="values",double_precision=15,force_ascii=False))
        tabs.append({"name":name,"title":title,"source":src,"cols":[titles.get(c,c) for c in cols],"rows":out,"guard":custom})
    lead=cases[(cases.method==primary)&(cases.evaluation=="expected")].copy();lead["reference"]=lead.reference.map(baselines)
    add("최종 비교","최종 정책의 미충족량·전력비·충족률","revision/effects.csv",lead,["split","reference","base_unmet","unmet","gain","lo","hi","extra_cost","cost_hi","service_pp","harm_pct"])
    for idx,r in dec.iterrows():
        mask=(cases.method==r.method)&(cases.evaluation==r.evaluation)&(cases.split==r.split)&cases.reference.isin(["v2|n4","uniform|n4","matched|n4"])
        dec.loc[idx,"기존 기준 최소 하한"]=cases.loc[mask,"lo"].min();dec.loc[idx,"최대 설비 위반"]=cases.loc[mask,"violations"].max()
    dec["method"]=dec.method.map(names)
    add("채택 판정","연구 채택 기준의 동시 충족 여부","revision/decisions.csv · 원래 기준과 추가 기준",dec,
        ["split","method","evaluation","weakest_gain","기존 기준 최소 하한","max_cost_upper","strong_lower","service_lower_pp","harm_upper_pct","최대 설비 위반"],True)
    initial=pd.read_csv(d/"decision_results.csv");keys=json.loads((d/"policy_lock.json").read_text())["families"].values()
    add("첫 실험","보완 전 개발에서 고정한 후보","decision_results.csv",initial[initial.name.isin(keys)],
        ["split","name","weakest_gain","max_cost_upper","service_lower_pp","harm_upper_pct","strong_lower","original","all_pass"])
    comp=pd.read_csv(d/"component_results.csv")
    add("구성요소","보정·조회·충전 규칙·동일 빈도 대조","component_results.csv",comp,["split","candidate","reference","gain","lo","hi","extra_cost","cost_hi"])
    q=pd.read_csv(d/"value/effects.csv");q=q[q.reference=="prior_value"]
    add("조회 가치","같은 횟수의 조회를 구매했을 때의 추가 가치","value/effects.csv · 이전 조회 선택기 대비",q,["split","anchor","budget","method","gain","lo","hi","extra_cost","replies_per_panel"])
    site=pd.read_csv(d/"site_results.csv");site=site[(site.method=="robust_projection")&(site.reference=="n4")]
    local=pd.read_csv(d/"site_revision/effects.csv");local=local[local.method.isin(["local","transport_NREL"])&(local.reference=="n4")]
    add("사이트 재생","세 사이트의 과거 접속시각에서 정책 비교","site_results.csv · site_revision/effects.csv",pd.concat([site,local]),["site","target","lag","method","days","sessions","gain","lo","hi","extra_cost","cost_hi","service_pp"])
    frontier=pd.read_csv(d/"site_revision/retrospective_frontier.csv").rename(columns={"scenarios":"조건 묶음","mean_cost_budget":"평균 비용 한도 $","optimistic_gain_ceiling":"미충족량 감소 상한 kWh"})
    add("사이트 사후 상한","2021년 결과를 알고 최적 혼합을 고를 때의 수학적 상한","site_revision/retrospective_frontier.csv · 독립 확증 성능과 별도",frontier,["site","조건 묶음","평균 비용 한도 $","미충족량 감소 상한 kWh"])
    add("신고 예측","도착 시점과 15분 후 실제 조기 출차 예측","human_scores.csv",pd.read_csv(d/"human_scores.csv"),["delay","landmark","model","n","available","brier"])
    h=pd.read_csv(d/"human_dispatch.csv");h=h[(h.schedule=="robust_projection") & h.lag.isin(["instant","sampled_capped","ten_min"])]
    add("신고 재생","지연 신고를 반영했을 때의 운영 효과","human_dispatch.csv",h,["target","lag","forecast","reference","gain","lo","hi","extra_cost","cost_hi","service_pp"])
    add("실측 전류","같은 시계열에서 확인한 지시 변화와 전류 응답","pilot_summary.csv",pd.read_csv(d/"pilot_summary.csv"),["site","period","events","sessions","detected","median_s","p90_s","sample_gap_s"])
    add("자유문장","합성 운전자 요청에서의 필드 추출 정확률","request_summary.csv",pd.read_csv(d/"request_summary.csv"),["split","method","minutes_correct","wh_correct","exact"])
    new=pd.read_csv(d/"text_revision_summary.csv").rename(columns={"time_correct":"출차 정답 건수","energy_correct":"에너지 정답 건수","exact":"모두 정답 건수"})
    dispatch=pd.read_csv(d/"text_revision_dispatch.csv").groupby("method").agg(차량당_미충족량=("unmet","mean"),차량당_비용=("cost","mean")).reset_index()
    new=new.merge(dispatch,on="method",validate="one_to_one")
    new.insert(1,"합성 요청 건수",24)
    add("새 문장 24건","새 표현 24건의 추출 정확도와 동일 차량 배정 96회의 평균","text_revision_summary.csv · text_revision_dispatch.csv",new,
        ["method","합성 요청 건수","출차 정답 건수","에너지 정답 건수","모두 정답 건수","차량당_미충족량","차량당_비용"])
    old=pd.read_csv(d/"text_revision_prior_recheck.csv").groupby(["split","method"]).exact.agg(["size","sum"]).reset_index().rename(columns={"size":"요청 건수","sum":"모두 정답 건수"})
    add("이전 표현 재검사","같은 수정 규칙을 이전 표현에 그대로 적용한 결과","text_revision_prior_recheck.csv",old,["split","method","요청 건수","모두 정답 건수"])
    data=k.ROOT/"build"/"workbook_tables.json";data.write_text(json.dumps(tabs,ensure_ascii=False,allow_nan=False))

if __name__=="__main__":run()
