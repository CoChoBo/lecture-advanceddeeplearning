# 환자 정상 Attention + 상대 RR 실험

새 실험은 **Dataset B, M0/M1/M2 세 모델**입니다. 사용자의 본 학습 승인이 반영되어 기본 실행은 준비부터 본 학습·최종 평가까지 자동 진행합니다. 기존 실험은 보존하고 W1 프로세스를 종료하지 않습니다.

## 업로드와 실행

`ECG_PatientAttention_RR_AutoRun.py` 파일 하나를 학교 서버 `project1/`에 올린 후 새 JupyterLab Terminal에서 실행합니다.

```bash
cd ~/lecture-advanceddeeplearning/project1
python -u ECG_PatientAttention_RR_AutoRun.py
```

기본 실행: 준비 → CPU Smoke → GPU Smoke/Pilot → 진단 PASS면 본 학습 → 최종 Test·보고서. Pilot5회는 총30회에 포함됩니다. 실행 스위치와 본 학습 승인은 모두 True입니다. 기존 W1과 GPU를 강제로 공유하지 않고, 클래스 붕괴·검증 실패·OOM이면 중단합니다.

개별 단계만 원할 경우, GPU가 비어 있을 때 **짧은 학습만** 명시적으로 실행할 수 있습니다.

```bash
python -u ECG_PatientAttention_RR.py --pilot
```

GPU 프로세스 목록을 CUDA 메모리 사용 전에 읽기 전용으로 확인합니다. 다른 작업이 있거나 확인할 수 없으면 중단합니다. P0/P1 같은 이전 실험 모델은 이번 실행 목록에 없습니다. M0/M1/M2 각각5epoch이며 이때 Test 지표는 계산하지 않습니다. 실행시간/예측분포/N/S/V F1은 `reports/pilot_report.md`, `pilot_summary.csv`, `pilot_review.json`에 저장합니다.

이번 버전은 승인이 이미 반영되어 한 명령으로 이어집니다. 아래는 개별 단계를 명시적으로 실행할 때만 필요한 명령입니다:

```bash
python -u ECG_PatientAttention_RR.py --train --approve-main-training
python -u ECG_PatientAttention_RR.py --evaluate
```

본 학습은 Pilot5회를 포함해 총30epoch까지 이어 학습합니다. Early Stopping7, Best=Validation Macro-F1입니다. Pilot에서 마지막2epoch가 단일 클래스 예측99.5% 이상이면 `REVIEW_REQUIRED`로 기록하여 본 학습을 차단합니다. 심각한 문제를 숨기거나 임의 모델 변경으로 우회하지 않습니다. Test는 세 모델의 본 학습이 모두 완료된 후 별도 `--evaluate`에서만 평가합니다.

## 모델과 초기값

| 모델 | 분류기 입력 | MLP | 파라미터 수 |
|---|---|---|---:|
| M0 | current128 + 상대RR2 | 130→128→3 | 68,739 |
| M1 | current, mean normal, signed diff, abs diff, RR2 | 514→128→3 | 117,891 |
| M2 | current, attention normal, signed diff, abs diff, RR2 | 514→128→3 | 150,659 |

CNN은 기존 `SharedCNN` 클래스를 그대로 추출했습니다: Conv1d3개,32/64/128,kernel5,padding2,ReLU,Conv1/2 뒤 MaxPool2,마지막 AdaptiveAvgPool1d(1),128차원. BatchNorm/추가 Encoder를 넣지 않았습니다. 공통 CNN과 MLP 마지막 층의 초기값은 세 모델에서 동일하고 M1/M2의 MLP 전체 초기값도 같습니다. CNN=seed42, MLP 첫 층=43, 출력층=44, Q/K=45의 명명된 초기화 Seed를 사용하며 전체 실험/Shuffle Seed는42입니다.

M0는 정상 **파형**을 사용하지 않지만 정상 RR과 공통 평가 집합 때문에 Oracle 구간을 사용합니다. 완전히 비개인화된 모델이라고 주장하지 않습니다.

M2: 4-head Q/K,head_dim32,단일 Cross-Attention. Head 평균 softmax 가중치로 **원래 정상 CNN 임베딩**을 가중합합니다. 사용되지 않는 V/O 학습 파라미터는 두지 않습니다. M1 대비 Q/K32,768개가 추가됩니다. Dropout0.1은 projected Q/K에 적용하여 가중치가 항상 양수·합1이 되게 합니다. Attention은 이상 확률이나 의학적 설명이 아닙니다.

## 데이터와 Oracle

- 기존 A/B Manifest는 읽기 전용으로 검증합니다. 이번 출력/학습은 B만 사용합니다. DS1/DS2와201/202 분리,원본144파일 해시 검증을 재사용합니다.
- 기존 T-wave 가변 구간을280점으로 보간한 캐시를 참조합니다. 파형 중복 저장/새 추출을 하지 않습니다. 현재 박동 관측 종료 후 분류이고 기존 delineation의 다음 R-peak/양방향 평활화로 엄격한 실시간 인과성은 주장하지 않습니다.
- patient/record/split/annotation 또는 beat-order gap/FQ/nonbeat/파형 실패마다 독립 세션입니다.
- 각 세션 최초 **연속 AAMI N5개**의 정답만 초기화에 사용합니다. 여기서 N은 AAMI 그룹이며 임상적으로 완전히 정상인 파형을 보장한다는 뜻이 아닙니다.
- 초기화 이전과 초기5개 제외. 이후 모든 유효 N/S/V를 각각 한 번 분류합니다. 추가 Window warm-up이나 S/V 선택 학습은 없습니다.
- M0/M1/M2의 Train/Validation/Test beat_id는 동일합니다. 정상 기준 파형은 고정하며 이후 정답으로 갱신하지 않습니다.

## 상대 RR

`RR_t=(R_t-R_(t-1))/360`, `RR_(t-1)=(R_(t-1)-R_(t-2))/360`.

1. `RR_ratio_prev=RR_t/(RR_(t-1)+1e-6)`
2. `RR_ratio_normal=RR_t/(median(초기 정상5개 사이4RR)+1e-6)`

절대 RR은 추적용 metadata에만 남고 모델은 두 비율만 받습니다. RR은 세션 경계를 넘지 않습니다. Train 평가 가능 박동의0.1%/99.9% quantile로 두 특징의 clipping bounds를 한 번 정하고 Val/Test에 그대로 적용합니다. 이 분위수는 사전 구현 선택이지 검증된 최적값이 아닙니다. 원래 비율과 클래스별 clipping 횟수를 함께 저장합니다. `rr_clipping.json`은 Train ID/원시비율 해시를 기록하고 변경을 감지합니다.

## 배치·학습·평가

Train은 세션 순서를 강제하지 않고 전역 Shuffle하여 batch128로 독립 학습합니다. 한 Batch에서 동일 세션의5개 정상 CNN 계산은 한 번 공유하고 그래프를 유지합니다. 매 Forward 최신 CNN으로 다시 계산하며 detach/과거 Epoch 임베딩 캐시는 없습니다. M0는 정상 CNN 계산을 건너뜁니다. Eval만 해당 pass의 고정 가중치로 정상 임베딩을 캐싱합니다.

AdamW lr3e-4/weight_decay1e-4, Train-only inverse-frequency CE `n/(3*n_class)`, 표준 weighted-mean CE, gradient clip1, FP32, Seed42입니다. 모든 모델의 배치/예산/평가 정책이 동일합니다. OOM이면 구조/배치를 자동 변경하지 않고 원인과 traceback을 보고합니다.

## 결과 위치

```text
ecg_comparative_research/patient_attention_rr/
  code/<source_version>/patient_attention_rr/
  runs/<timestamp_uuid>/
    config.json, RUN.json, PREPARED.json, rr_clipping.json
    split_manifest_reference.json
    inputs/B/train|validation|test/
      beats.csv, normal_indices.npy, sessions.json, evaluation_ids.csv
      coverage.json, patient_coverage.csv, excluded_beats.csv, rr_clipping_counts.csv
    experiments/M0|M1|M2/
      model_structure.json, config.json, loss_policy.json
      train_history.csv, history.json, batch_log_epoch_XXX.csv
      model_weights/epoch_XXXX.pt, best_checkpoint.json, last_checkpoint.json
      PILOT_COMPLETE.json, TRAINING_COMPLETE.json
      validation|test/metrics.json, classification_report.csv, confusion_matrix.png
      test/beat_predictions.csv, relative_rr_analysis.csv
      test/attention_analysis.csv                 # M2만
    reports/pilot_report.md, pilot_summary.csv, pilot_review.json
    reports/comparison_summary.md, comparison_summary.html
    reports/common_beat_metrics.csv, relative_RR_class_distribution.csv
    figures/, logs/workflow.log
```

학교 서버의 폴더명 권한 문제를 피하기 위해 저장 폴더는 `model_weights`를 사용합니다.

원본/캐시/입력/체크포인트 해시를 검증합니다. 중단 후 동일 명령·Run은 마지막 완료 epoch부터 재개하며 부분 epoch는 다시 수행합니다. `--run-dir 절대경로`로 고정하거나 `--new-run`으로 새 결과를 만듭니다. 소스/설정/패키지가 달라지면 기존 결과를 덮어쓰지 않습니다.

## 추가 명령

`--inspect`: 서버/GPU 읽기 전용 조사. `--prepare`: CPU 준비만. `--smoke`: CPU Smoke만. `--smoke --smoke-device cuda`: GPU가 비어 있을 때 GPU Smoke. `--test`: Synthetic 단위 테스트. `--report`: 현재 완료 결과만 N/A를 구분하여 보고서 생성. `--print-config`: 설정 JSON 출력.

Phase1/캐시 후보가 여러 개면 `--phase1 results/ecg_datasets_v1_seed20261105 --baseline ecg_comparative_research/baselines/xia2023_cnn_transformer`를 지정합니다. `--grid`로 완료된 Grid Run을 지정하면 기존 Validation 선정 B대표와 공통 beat_id를 비교합니다. 자동 선택은 Grid의 frozen selected_top6에서 B 첫 조합이며 Test 최고점 선택이 아닙니다.

기존 Baseline/Grid와 평가 대상이 달라 full/common beat 결과·Coverage를 구분합니다. 초기화가 불가능한 세션 제외로 평가 집합에 선택 편향이 있을 수 있습니다. 단일 Seed와 추가 파라미터 효과를 고려하고, 유의성 검정 없이 일반화 개선을 확정하지 않습니다.
