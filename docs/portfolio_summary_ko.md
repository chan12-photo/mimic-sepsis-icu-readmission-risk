# 포트폴리오 요약

이 프로젝트는 MIMIC-IV 기반 패혈증 ICU 환자를 대상으로, ICU 퇴실 직전의 임상 신호가 72시간 이내 ICU 재입원 또는 사망 위험과 어떤 관련이 있는지 분석한 데이터사이언스 캡스톤입니다.

## 핵심 질문

ICU 퇴실 직전 24시간의 활력징후, 검사결과, SOFA/GCS, 치료강도 지표를 이용해 퇴실 후 단기 악화 위험을 구분할 수 있는가?

## 강점

- 환자 단위 반복 입원을 고려해 `subject_id` 기준 grouped cross-validation을 사용하도록 정리했습니다.
- feature는 index ICU outtime 이전 데이터만 사용하도록 설계되어 post-discharge leakage 위험을 줄였습니다.
- outcome, 다음 ICU 입실시간, discharge metadata, ID 컬럼은 모델 입력에서 제외했습니다.
- lactate, ABG, bilirubin, INR/PTT처럼 선택적으로 측정되는 변수는 단순 생리값이 아니라 측정 편향 및 치료강도 marker로 해석합니다.

## 공개 시 주의점

MIMIC-IV 원자료와 patient-level derived CSV는 공개 GitHub에 올리면 안 됩니다. 이 repo는 코드, 스키마, aggregate audit, 문서 중심으로 공개하고, 원본 데이터는 로컬 또는 credentialed environment에만 보관하는 구성이 안전합니다.

## 보강된 부분

- 72시간 readmission label을 분 단위 기준으로 고정했습니다.
- BigQuery billing project를 환경변수 `MIMIC_BILLING_PROJECT`로 분리했습니다.
- row-level CV 대신 `StratifiedGroupKFold(subject_id)`를 사용하도록 모델링 코드를 수정했습니다.
- planned/transfer/observation issue가 있는 행을 제외한 sensitivity cohort count를 별도 저장하도록 했습니다.
