# 그리드 결과 분석 및 환자 적응형 실험 변경

## 검증

{'status': 'PASS', 'completed_grid_runs': 36, 'completed_CLS_runs': 6, 'evaluation_hashes_checked': 1428, 'confusion_matrices_recomputed': 84, 'duplicate_prediction_ids': False, 'common_evaluation_populations_verified': True, 'validation_only_top6_verified': True, 'missing_model_weights_expected': True, 'raw_source_not_reverified': True}

가중치 .pt와 원본 ECG는 분석용 ZIP에 없어 재검증하지 않았다. 평가 파일 해시와 예측 CSV의 Confusion Matrix/고유 ID/확률을 직접 확인했다.

## Validation으로 선택한 각 데이터셋의 최고 조합

| id | dataset | validation_macro_f1 | validation_S_f1 | test_macro_f1 | test_S_precision | test_S_recall | test_S_f1 | test_N_f1 | test_V_f1 | training_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M3_SEQ15_RR2_DATASET_A_SEED42 | A | 0.9826 | 0.9598 | 0.8978 | 0.9922 | 0.6571 | 0.7906 | 0.9899 | 0.9128 | 109.8393 |
| M2_SEQ15_RR1_DATASET_B_SEED42 | B | 0.5949 | 0.4623 | 0.6356 | 0.0504 | 0.0553 | 0.0528 | 0.9563 | 0.8978 | 85.1904 |

Test 열은 최종 보고용이며 다음 실험 설정 선택에는 사용하지 않았다. A/B Test 환자와 분포가 다르다.

## 모델별 Validation 평균

| dataset | model | validation_macro_f1 | validation_S_f1 | training_seconds |
| --- | --- | --- | --- | --- |
| A | M1 | 0.9668 | 0.9276 | 270.1518 |
| A | M2 | 0.9640 | 0.9172 | 148.0986 |
| A | M3 | 0.9627 | 0.9159 | 140.4167 |
| B | M1 | 0.4143 | 0.0684 | 153.9067 |
| B | M2 | 0.5320 | 0.2727 | 84.1334 |
| B | M3 | 0.4716 | 0.2455 | 78.4549 |

## Window 길이별 Validation 평균

| dataset | sequence_length | validation_macro_f1 | validation_S_f1 | training_seconds |
| --- | --- | --- | --- | --- |
| A | 10 | 0.9527 | 0.8899 | 175.9830 |
| A | 15 | 0.9763 | 0.9506 | 196.4617 |
| B | 10 | 0.4616 | 0.1727 | 101.1526 |
| B | 15 | 0.4837 | 0.2184 | 109.8440 |

## RR별 Validation 평균

| dataset | rr_dim | validation_macro_f1 | validation_S_f1 | training_seconds |
| --- | --- | --- | --- | --- |
| A | 1 | 0.9575 | 0.9022 | 187.3898 |
| A | 2 | 0.9678 | 0.9288 | 183.8015 |
| A | 3 | 0.9682 | 0.9298 | 187.4757 |
| B | 1 | 0.5023 | 0.2233 | 108.3350 |
| B | 2 | 0.4549 | 0.1710 | 100.6725 |
| B | 3 | 0.4608 | 0.1924 | 107.4874 |

## Baseline을 동일한 그리드 Test 박동에 다시 평가

| dataset | model | total | accuracy | macro_f1 | S_precision | S_recall | S_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | Xia baseline on grid-identical Test IDs | 12517 | 0.9712 | 0.8522 | 0.7928 | 0.6260 | 0.6996 |
| B | Xia baseline on grid-identical Test IDs | 40496 | 0.9375 | 0.6064 | 0.1845 | 0.0525 | 0.0818 |

기존 Baseline의 전체 Test 숫자와 직접 비교하면 전처리/10-RR-history 제외 조건 때문에 분모가 다르다. 위 표는 확률 CSV에서 동일 beat_id로 재계산한 결과다.

## CLS 해석

CLS의 Test Macro-F1 변화는 A에서 -0.41/-1.27/+1.06pp, B에서 -0.21/-0.40/+1.62pp로 방향이 일정하지 않다. 원본10epoch와 CLS12~24epoch의 예산도 달라 순수 CLS 효과로 단정하지 않는다.

## 새 GRU 실험 변경

CNN 3층 유지, Window5→15, 정상 초기 K5 유지, RR_prev/정상 상대RR만 사용, Train-only inverse-frequency CE 가중치 활성화, CLS 추가 안 함. 10개 모델 A/B 전체에서 같은 설정을 유지한다.

CNN3: B Validation 평균0.5320으로 CNN5 0.4716/Pure0.4143보다 높았다. 15박동: A0.9763 vs10박동0.9527, B0.4837 vs0.4616. RR_prev 단독은 B 평균0.5023으로 RR2 0.4549/RR3 0.4608보다 높았다.

이는 다음 실험의 출발점이며, Grid M2의 intra Transformer나 Seq2Seq 미래 문맥을 새 모델에 추가하지 않는다. 마지막 현재 박동까지의 과거 Window만 사용한다.

가중 CE는 Train의 심한 클래스 불균형을 근거로 사전 고정한 정책이다. S Recall 증가가 Precision 하락을 동반할 수 있어 함께 보고한다. AdamW/CE/Oracle 초기화는 기존 Focal/RMSprop 그리드와 다른 연구 조건이다.

## 자동 실행

사용자 본 학습 승인에 따라 Prepare/Smoke/Train/Evaluate/Report 실행 스위치를 모두 True로 한 별도 파일을 제공한다. 검증 실패 시 중단하고 완료된 것으로 표시하지 않는다. 기존 GPU 작업은 종료하지 않는다.

## 해석 제한

단일 Seed·10epoch 탐색 결과다. Oracle 초기화와 Window warm-up으로 평가 가능 집합이 바뀌므로 full/common beat 결과와 Coverage를 함께 본다. Test 결과로 추가 모델을 선택하거나 튜닝하지 않는다.
