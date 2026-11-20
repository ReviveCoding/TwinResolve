"""Resolve the execution inventory against attributable output artifacts."""
from pathlib import Path
import sys
import pandas as pd
p=Path(sys.argv[1])
rows=[
('초기 제어기와 모집단·행동 이력','이전 연구 및 이번 재현','유보 64묶음, 4,096 차량','기존 코드의 주 비교 재계산','reproduced/original_v1_rerun.log'),
('개인 이력·사이트 전이·확률 경계 보정','실측 재실행','세션 파일 8개, 전류 파일 201개','시간/사용자·외부 사이트 기준','reproduced/observed_verification.json'),
('GP 저장 계획·운전자 계약','모의 재실행','기존 계획·계약·보상 민감도','동일 저장·무저장 및 균등 보상 대조','reproduced/T6_paired.csv'),
('Q×A×R 및 제어 절제','신규 모의 확인','37정책, 확인 128·스트레스 32묶음','동일 정보·동일 블록','contrasts.csv'),
('38개 메뉴와 최강 상수 규칙','신규 모의 확인','두 번의 독립 확인 128+128묶음','구성 선택·강도·고정 규칙·재배치','constant_control_effects.csv'),
('개별 보정 성분과 조합의 가치','신규 보충 확인','16개 부분집합, 새 확인96·스트레스24묶음','24개 순서의 정확한 평균 한계기여','component_attribution.csv'),
('차량별 피해·위험 회피','모의 탐색','벌점 8개, 2분할','상위 10% 손해와 평균 동시 측정','tail_policy.csv'),
('지연·식별·공용슬롯·첫 명령','완전열거 및 수치검산','관측90, 공유18, 명령1200, 식별16','단순화한 문제의 이론 확인','timely_information.csv'),
('실측 예측기와 제어기 직접 결합','신규 모의 확인','26개 조합, 유보 64묶음','시간대 예측표와 실측 전류 계수 사용','forecast_control.csv'),
('시계열 Transformer와 외부 맥락','실측 학습','11개 구성×3시드','같은 업데이트·입력량. 공개 시점 복원 한계','context_pretraining.csv'),
('모델 내부 표현 개입','독립 배터리 모의평가','15방법, 시험 1,536쌍','비교 상태가 주어진 개입량 복원','mechanism_rank.csv'),
('Qwen3-4B·저랭크 지도학습','CPU로 범위를 줄여 실행','3개 훈련군×3시드, 유보 256과제','동결된 기저 모델과 4행동 출력 헤드','operator_summary.csv'),
('언어 대신 구조화 상태 학습','실행','동일 144학습·256시험','문자 회귀, 정규화한 상태 결정트리 및 명시적 규칙','operator_state_controls.csv'),
('Qwen3-VL 시각 행동','로컬 렌더러에서 실행','동일 48개 이미지/텍스트 짝과제','버튼 선택으로 최종 상태 생성','vision_summary.csv'),
('운영 API 및 SQL 추적','실행','256 짝요청, 정상256/오류1024','동일 프로세스에서 측정','serving_audit.json'),
('날짜순 분포 변화·경보 후 예측 복구','실측 시험','Caltech 1,829·JPL 3,086세션','개발 경보 기준 고정. 실제 장애 정답 시각 미확보','arrival_monitor.csv'),
('사용자 단위 기여 제한','실측 집계','상한4×예산5×잡음32','단일 히스토그램 효용 평가','privacy_utility.csv'),
('전용 GPU의 모든 어텐션 LoRA·장기 도구 궤적','미실행','별도 GPU 연구가 장치 사용 중','이번 출력층 학습의 범위 밖',''),
('현장 충전 지시의 실제 처리 효과','미실행','계측·제어 권한을 가진 현장 연구 필요','현재 운영 성능은 실제 실행한 시뮬레이션 기준','')]
if (p/'mechanism_transformer.csv').exists():rows.append(('시계열 Transformer 물리 상태 개입','추가 모의평가','같은 1,536쌍과 15개 비교군','MLP와 동일 배터리 자료와 같은 투영 대조','mechanism_transformer.csv'))
if (p/'engine_summary.csv').exists():rows.append(('추론 엔진 CPU 벤치마크','실행 범위는 결과표 기준','기록된 완료 요청','가중치와 엔진·캐시·동시성 표기','engine_summary.csv'))
if (p/'engine_attempts.csv').exists():rows.append(('Qwen3-4B AWQ 원본의 엔진 간 속도','초기화/복구 시도, 완료 요청 0','CPU 메모리 제약에서 가중치 적재 또는 준비 추론 중 종료','속도비 미측정. 4B GGUF와 0.6B 결과는 독립 측정','engine_attempts.csv'))
for z in rows:
 if z[-1] and not (p/z[-1]).exists():raise FileNotFoundError(z[-1])
pd.DataFrame(rows,columns=['기술','실행구분','범위','해석','근거파일']).to_csv(p/'technical_coverage.csv',index=False)
