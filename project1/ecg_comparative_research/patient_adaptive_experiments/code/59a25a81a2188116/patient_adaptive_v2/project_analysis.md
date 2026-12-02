# 기존 프로젝트 조사 및 설계 차이

## 확인한 실제 파일

- `xia2023_baseline/preprocessing.py`, `model.py`, `train.py`, `utils.py`
- 내려받은 `xia2023_baseline/xia_baseline_full/baselines/xia2023_cnn_transformer/`의 소스·A/B cache·학습 기록·평가 파일
- 현재 `ecg_grid/{data,models,engine,workflow,statistics}.py`와 `ECG_Transformer_GridSearch_Fast36.py`
- Phase1 Notebook `baseline/ECG_AB_3blocks.ipynb` 및 기존 검증 스크립트

| 기능 | 확인 상태 | 실제 구현/처리 |
|---|---|---|
| A/B 원본 분할 | 구현되어 재사용 가능 | Phase1 Manifest/완료·해시 검사, A 시간 구간, B DS1/DS2 |
| MLII/annotation/N/S/V | 구현되어 재사용 가능 | WFDB, N=NLRej / S=AaJS / V=VE, F/Q·비박동 제외 |
| 201/202 | 구현되어 재사용 가능 | common 환자 ID 일치 검사, B의 DS1에서201 제외 |
| T-wave/280 | 구현되어 재사용 가능 | 가변 T-end→T-end 구간, raw mV 선형280점 보간 |
| RR_prev | 구현되어 있지만 수정 필요 | 기존 참조를 보존하되 새 연속 세션 경계에서 재계산·리셋 |
| 기존 CNN/Transformer | 구현되어 재사용 가능 부분 존재 | Grid M2=Conv3 + intra Transformer + inter Transformer, M3=Conv5. 이중 Transformer 구조를 그대로 W모델로 오인하지 않음 |
| Focal Loss/RMSprop | 구현되어 있음 | 새 요청의 CE/TBPTT/AdamW와 다르므로 이번 10개 모델에서는 CE/AdamW 공통 사용 |
| 통계/Phase1 Audit | 구현되어 재사용 가능 | 별도 패키지에 읽기 전용 스냅샷, 원본 해시/출처 기록 |
| W1~W6 / W5-T/W6-T | 새로 구현 필요 | 기존 파일에서 발견하지 못함. 이번 별도 모듈에 구현 |
| State-Delta / TBPTT / Oracle | 새로 구현 필요 | 기존 그리드는 Seq2Seq, 이번 모델은 마지막 박동 분류/chronological session |
| 실제 서버 진행 상태 | 확인 불가 | 사용자 로그로 Fast36 실행 중임을 알지만 원격 프로세스에는 연결하지 않음 |
| 원본 MIT-BIH/Phase1 전체 | 로컬 확인 불가 | 내려받은 cache는 존재, raw data/mitdb는 없음. 서버에서 필수 검증 |
| 서버 CUDA/GPU | 현재 확인 불가 | 이전 제공 화면 RTX5000 Ada 32GB. 이번 로컬은 Torch CPU 빌드이며 서버 GPU 테스트를 주장하지 않음 |

## 중요한 연구 설계 차이

1. 사용자 확인에 따라 입력은 기존 cache 그대로 유지. 분류는 현재 박동 관측 종료 후. 모델에 다음 박동/RR_next를 넣지 않지만 기존 delineation은 다음 R-peak/양방향 평활화를 쓰므로 엄격한 온라인 인과성을 주장하지 않음.
2. 정상 기준은 정답 N K개를 요구하는 Oracle. 모든 10개 모델은 같은 초기화/제외 정책을 사용해 평가 beat ID가 동일하도록 함. Baseline과는 별도 교집합 평가.
3. 세션은 record/split/원본 continuity와 파형 성공 여부로 구성. 동일 환자의201/202도 record 경계에서는 독립 상태.
4. W5-T/W5-D 사이 Beat Token과 Head는 동일. Delta projection/type/token은 추가 파라미터. Late Fusion은 Head 차원이 다름.
5. CNN 업데이트 후 정상 기준 파형의 임베딩을 TBPTT마다 새로 계산. 상태 값은 유지하지만 그래프는 구간에서만 연결.
6. 이 연구는 10개 새 모델 간 비교가 우선. 기존 Baseline과 Loss/Optimizer/초기화/평가 대상이 달라 순수 아키텍처 효과로 해석할 수 없음.
7. 그리드 결과를 참고해 CNN/예산을 바꿀 수 있으나 자동 변경하지 않음. 수정 후 새 Run/Config/소스 해시를 생성해야 함.

## 기본 20개 실험

W1/W2/W3/W4/W5/W6/W5-T/W6-T/W5-D/W6-D 각각 A/B. 기본100epoch, Early Stopping15, AdamW0.0003, CE, Seed42. 최대20개 장시간 학습을 자동 시작하지 않음. `--train --approve-training`를 사용자가 직접 실행해야 함.


## v2 ?? ? ??
???36+CLS6?84? Validation/Test Confusion Matrix? ?? ??1428? ??? ????. Test ?? ?? ??? ?? ???. CNN3 ??, Window15, RR_prev ??, Train-only inverse-frequency CE?20? ??? ?? ????. ?? AutoRun ??? Prepare/Smoke/Train/Evaluate/Report? ?? ?????. ??v1 ??/?? ??/??? ???? ???. ??? grid_analysis.md? grid_design_basis.json ??.
