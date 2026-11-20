from pathlib import Path
import json,numpy as np,pandas as pd
from inference import panels
R=Path(__file__).resolve().parents[1];D=R/'data';O=R/'results';P=O/'panel';registry=json.load(open(D/'registry.json'))
def first(path):return pd.read_csv(O/path) if (O/path).exists() else pd.DataFrame()
def tab(d,key):
 return {r[key]:r for r in d.to_dict('records')} if len(d) else {}
def assemble():
 pulse=tab(first('pulse.csv'),'id');query=tab(first('query.csv'),'id');field=tab(first('field.csv'),'id');iv=first('intervals.csv');interval=tab(iv[iv.subset=='all'],'id')
 exact=first('oracle_instances.csv');oracles=tab(exact.groupby('id',as_index=False).agg(n=('instance','size'),value=('objective','mean')),'id')
 upstream=tab(pd.DataFrame(json.load(open(O/'upstream.json'))),'id')
 fsite=first('site_days.csv.gz');native=first('native_episodes.csv');raw_ind=first('native_independent.csv');raw_stress=first('native_stress_episodes.csv');archive=json.load(open(O/'archive_reproduction.json'));rr=first('trace_audit.csv');data=[]
 for c in registry['cells']:
    id,fam,env,arm=c['id'],c['family'],c['condition'],c['arm']
    row=dict(cell_id=id,family=fam,condition=env,arm=arm,label_ko=c['label_ko'],status='pending',unit='',n=np.nan,score_metric='',score=np.nan,unmet_kWh_per_session=np.nan,cost_USD_per_session=np.nan,service_rate=np.nan,issued_violations=np.nan,source='',qualification_ko='')
    def add(status,n,unit,metric,val,source,why=''):
        row.update(status=status,n=n,unit=unit,score_metric=metric,score=val,source=source,qualification_ko=why)
    reg=int(env=='stress')
    if fam=='R':
        if arm=='hist262':add('archive_reference_only',262144,'archived sessions','',np.nan,'../archive/results/prior_policy_reference.json','원 보고서 집계만 보존. 262,144세션의 원본 행동별 대장과 시드를 확보하지 못했다.')
        elif arm=='tariff':
            jt=O/'archive_tariff.json';a=json.load(open(jt)) if jt.exists() else {}
            if len(a)==2:add('matched_execution',sum(v['raw_sessions'] for v in a.values()),'archived synthetic sessions','max_abs_error',max(v['raw_max_abs_difference'] for v in a.values()),'archive_tariff.json','원 모집단에서 이전 혼합의 여섯 구성 정책과 3개 선택기 시드를 재실행했다.')
        else:
            n,met,score,file={'plant131':(131072,'max_abs_error',archive['plant'],'plant.json'),'factual363':(363,'maximum_prediction_difference_A',archive['factual_prediction_max_diff'],'neural.json'),'probe':(232,'max_algebra_error',archive['pulse'],'pulse.json'),'query':(16384,'max_abs_error',archive['acquire'],'acquire.json')}[arm]
            add('matched_execution',n,{'probe':'algebraic checks','factual363':'factual events','query':'two-EV test cases','plant131':'synthetic sessions'}[arm],met,score,'../archive/replayed/'+file)
    elif fam=='K':
        a=upstream.get(id)
        if a:add('matched_execution',a.get('cases',1),'published or analytic fixtures','passed',int(a['pass_']),'upstream.json','공개 코드 또는 원 수식과 독립 수치해를 소형 입력에서 대조했다. 복수 최적해에서는 목적값을 사용했다.')
    elif fam=='F':
        a=field.get(id)
        if a:add('matched_execution' if env=='unseenSite' else 'limited_execution',a['n_sessions'],'field sessions','session_macro_MAE_A',a['mae_A'],'field.csv','Office 1 전체를 시험에만 사용했다.' if env=='unseenSite' else '이전 전류 시험 이후의 새 파일과 주다. 프로젝트의 2021년 운영 자료보다 앞선 기간이어서 더 늦은 달력 시험은 미확인이다.')
    elif fam=='P':
        a=pulse[id];add('matched_execution',a['n'],'paired simulated cases','regret_A_slots',a['regret'],'pulse.csv','추론기는 고정 지연을 가정한다. 실제 모의 응답은 조건별로 달리했다.')
    elif fam=='V':
        a=query[id];add('matched_execution',a['n'],'paired two-EV cases','regret_A_slots',a['regret'],'query.csv','기록 종류는 고정 지연 개발 6,000건에서 선택했다.')
    elif fam=='E':
        a=interval[id];add('limited_execution',a['observations'],('observed field events' if env=='fieldObserved' else 'simulated command observations'),'coverage_90',a['coverage'],'intervals.csv','+12초 현장 전류 또는 모의 공개 지시의 실측 피복률. 모의는 두 미래일 중 첫날을 쓰고 현장의 후기 달력 제약은 F와 같다.')
    elif fam=='O':
        a=oracles[id];add('matched_execution' if arm in ('onlineExact','fullInfo','relax') else 'limited_execution',a['n'],'micro-instances','mean_objective',a['value'],'oracle_instances.csv','두 번째 슬롯부터 시나리오를 공개한 유한 문제. M·T는 이 목적의 국소·확실성등가 모형이다.')
    elif fam=='I':add('requires_prospective_site',0,'randomized site blocks','',np.nan,'','운영기관 참여, 무작위 배정 및 실제 제어·계량 기록이 필요하다.')
    elif fam=='T':
        if env.startswith('NREL'):
            add('no_eligible_data',0,'eligible post-cutoff site-days','',np.nan,'../data/nrel_source_audit.json','공개 NREL 표의 마지막 접속일과 이전 평가의 마지막 날이 모두 2021-10-11이다.')
        elif len(fsite):
            a=fsite[(fsite.id==id)&(fsite.target=='declared_timestamped')]
            if a.empty and arm=='ASAQC':a=fsite[(fsite.id==id.rsplit('.',1)[0]+'.QCfast')&(fsite.target=='declared_timestamped')]
            if len(a):
                w=a.n.to_numpy();v=np.average(a.unmet,weights=w)
                add('limited_execution',len(a),'site-days with a timestamped request','unmet_kWh_per_session',v,'site_days.csv.gz','새 접속·신고 시각의 모의 재생. 차량 수용 한도·응답과 설비 한도 및 이전 정책의 일부를 가정했다. 실제 충전 효과는 미측정이다.'+(' 시설용 FULL은 선형 점수 및 이전 조회를 사용하는 이식이다.' if arm in ('FULL','FULLsite') else '')+((' 공개 ASA-QC 원 코드와 단일 차량 해석해에 공통 8A 투영을 적용했다.' if (O/'site_asaqc_port.csv.gz').exists() else ' 공개 선호 격자 이식의 원 코드 동작 동등성을 확보하지 못했다.') if arm=='ASAQC' else ''))
                row.update(unmet_kWh_per_session=v,cost_USD_per_session=np.average(a.cost,weights=w),service_rate=np.average(a.service,weights=w),issued_violations=a.issued_violations.max())
    else:
        envkey=env;rank=None;status='limited_execution';msg=''
        if fam in ('B','A','Q','C'):envkey='legacy'
        if fam=='B':
            rank=None if arm in ('ASAQC','ASAPM','sustainMPC') else ('FULLintegrated' if arm=='FULL' else arm)
            if arm in ('H0735','select38','mix50','frozen1','frozen4','old4h','neutral6h','tariff6h','costmix','uniformJoint','sameInfoJoint'):status='matched_execution';msg='보관 정책을 새 고정 차량군에 적용한 운영 주 평가다.'
            elif arm in ('RR','EDF','LLF','sLLFgrid'):msg='공통 정수 설비에서의 이식. 공용 구현 원형과 첫 지시의 전체 상태별 동등성은 미확인이다.'
            elif arm in ('ASAQC','ASAPM','sustainMPC'):msg='고정 버전 공개 원 코드의 연속 제안에 공동 정수 투영을 적용했다. 독립 표집 패널당 하루로 표본 규모가 다르다. 별도 등가성 시험에서 대규모 이식본과 실제 동작이 달랐다.'
            else:msg='32개 시나리오를 평균 서비스 요구량으로 줄인 6시간 계획이다. FULL에는 그래프, 균일 이력의 전류표와 조회 수단에 대한 구현 가정이 있다.'
        elif fam=='A':rank='A_'+arm;msg='공통 6시간 근사 계획과 실제 짝지은 후보 표적. 직접 개입·피해 일치는 보정 후보 단위이며 유한차분 구현은 복합 스칼라 손실을 사용한다.'
        elif fam=='Q':rank='Qv2_'+arm;msg='동일 미래에서 세 가지 두 판독값 묶음과 미조회를 실제 정책으로 재생해 학습한 사전 가치. 각 묶음의 가용성을 선택 전에 가렸다. 모의 차량·근사 계획의 효과다.'
        elif fam=='C':
            model,m=arm.rsplit('_',1);suffix={'0':'0','half':'0.5','1':'1','2':'2'}[m];rank=(('FULLintegrated' if m=='1' else 'FULLintegrated_'+suffix) if model=='FULL' else (model if m=='1' else 'cost_'+model+'_'+suffix));msg='고정 후보 승수의 운영 민감도. 승수는 할당량에도 작용하며 원형 흐름 계획은 요금 순서를 보존한다. 손실 목적계수만 바꾼 시험은 아니다.'
        elif fam=='G':
            reg=0;envkey={'normal':'legacy','phaseBottleneck':'phase'}[env]
            rank=('GraphNet_'+arm if arm in ('set','graph','shuffle','noPhase','noFeeder','tcnSet') else 'Repair_'+arm)
            msg='동일 차량군 운영 재생. 신경망은 과거 이력과 실제 위상 간선을 읽는다. 복원은 32시나리오·3슬롯 정수 메뉴로 한정하며 전체 기본 계획은 근사한다.'
        elif fam=='S':
            reg=int(env.endswith('S'));envkey=env[:-1] if env.endswith(('N','S')) else env
            rank=None if arm=='ASAQC' else ('FULLintegrated' if arm=='FULL' else arm)
            if arm in ('H0735','frozen4') and env not in ('lateQuery','missing','phaseMissing'):status='matched_execution'
            msg='페어링한 동일 외생 입력의 5분 슬롯 환경. 60초 결측은 슬롯 평균 반영, 요금·용량·응답은 환경별 변경이다. P0/P1 운영 계획은 시나리오 평균 근사다.'
        pre=f'3_{reg}_{envkey}_';arr=None;src=''
        if rank=='select38':
            arr=panels(id);src='panel/'+pre+'select38_{0,1,2}.npz'
        elif rank:
            paths=[P/(pre+rank+'.npz')]
            alt={'FULLintegrated':['FULLneural','FULL']}.get(rank,[])
            if fam=='G':alt+=['G_'+arm]
            if fam=='Q':alt+=['Q_'+arm]
            if fam=='C' and arm.startswith('FULL_') and m!='1':alt+=['cost_FULL_'+suffix]
            for z in alt:paths.append(P/(pre+z+'.npz'))
            for path in paths:
                if path.exists():
                    arr=np.load(path)['panels'];src='panel/'+path.name
                    if path.stem!=pre+rank:msg+=' 이 셀은 중간 이식본으로만 수치화했다.'
                    break
        if arr is not None:
            val=float(arr[:,0].mean());add(status,len(arr),'independent synthetic panels','unmet_kWh_per_session',val,src,msg)
            row.update(unmet_kWh_per_session=val,cost_USD_per_session=arr[:,1].mean(),service_rate=arr[:,2].mean(),issued_violations=float(arr[:,4].max()))
        elif (fam=='B' and arm in ('ASAPM','ASAQC','sustainMPC')) or (fam=='S' and arm=='ASAQC'):
            table,where=(raw_stress,'native_stress_episodes.csv') if fam=='S' else ((raw_ind,'native_independent.csv') if len(raw_ind) else (native,'native_episodes.csv'))
            a=table[table.id==id] if len(table) else pd.DataFrame();n=a.panel.nunique() if len(a) else 0
            if len(a):
                val=a.unmet.mean();add('limited_execution',n,'independent synthetic panels','unmet_kWh_per_session',val,where,msg+(' 원 코드 1패널 16일. 결측·잡음의 난수는 대규모 이식과 다를 수 있다.' if fam=='S' else '')+(' 당월 초기 피크·완전 청구기간이 없어 월 청구 수익은 검증하지 않았다.' if arm=='ASAPM' else ''))
                row.update(unmet_kWh_per_session=val,cost_USD_per_session=a.cost.mean(),service_rate=a.service.mean(),issued_violations=a.violations.max())
    data.append(row)
 res=pd.DataFrame(data);assert len(res)==487 and res.cell_id.nunique()==487;res.to_csv(O/'execution_ledger.csv',index=False);return res
if __name__=='__main__':print(assemble().groupby('status').size().to_dict())
