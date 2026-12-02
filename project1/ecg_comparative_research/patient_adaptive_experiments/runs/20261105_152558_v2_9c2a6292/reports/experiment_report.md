# 환자 적응형 ECG 실험 보고서

## 1. 실험 개요

공유 CNN + Oracle 정상 초기화 + 고정 기준 + 선택적 GRU/피드백 + Transformer. 미완료 결과는 N/A로 표시한다.

Oracle Initialization: 각 세션 최초 연속 N K개의 정답만 초기화에 사용한다. 이후 라벨은 Loss/지표에만 사용한다.

정상 초기 K박동을 GRU에 재입력하지 않는다. 첫 평가 박동부터 한 번씩 갱신한다. K<L이면 Window 완성까지 예측을 지연한다.

설정: {'seed': 42, 'input_policy': 'offline_legacy_tend', 'normal_init_beats': 5, 'window_size': 15, 'stride': 1, 'sample_length': 280, 'embedding_dim': 128, 'cnn_channels': [32, 64, 128], 'cnn_kernel': 5, 'cnn_pool_after': [0, 1], 'transformer_layers': 2, 'attention_heads': 8, 'ffn_dim': 256, 'dropout': 0.1, 'label_embedding_dim': 16, 'gru_hidden_size': 128, 'gru_num_layers': 1, 'prototype_detach': False, 'state_reset_each_beat_control': False, 'tbptt_steps': 32, 'optimizer': 'AdamW', 'learning_rate': 0.0003, 'weight_decay': 0.0001, 'loss': 'cross_entropy', 'class_weights': 'inverse_frequency', 'max_epochs': 100, 'early_stopping_patience': 15, 'gradient_clip_norm': 1.0, 'device': 'auto', 'cpu_threads': 2, 'allow_busy_gpu': False, 'minimum_free_gpu_MiB': 1024, 'amp': False, 'execution': {'auto_run': True, 'prepare': True, 'smoke': True, 'train': True, 'evaluate': True, 'report': True, 'training_authorized': True}, 'design_basis_sha256': '92a987a9b2047ac533b4242f7c89510c373702c39a9674d43c5ba6a3115d535a'}

## 2. 전체 결과

   Model  A accuracy  A macro_f1  B accuracy  B macro_f1  A/B Gap (pp)
Baseline    0.969284    0.849599    0.932355    0.609046     24.055322
      W1         N/A         N/A         N/A         N/A           N/A
      W2         N/A         N/A         N/A         N/A           N/A
      W3         N/A         N/A         N/A         N/A           N/A
      W4         N/A         N/A         N/A         N/A           N/A
      W5         N/A         N/A         N/A         N/A           N/A
      W6         N/A         N/A         N/A         N/A           N/A
    W5-T         N/A         N/A         N/A         N/A           N/A
    W6-T         N/A         N/A         N/A         N/A           N/A
    W5-D         N/A         N/A         N/A         N/A           N/A
    W6-D         N/A         N/A         N/A         N/A           N/A

## 3. S 클래스

   Model  A S precision  A S recall   A S f1  B S precision  B S recall   B S f1
Baseline       0.781609    0.611236 0.686003       0.175649    0.050488 0.078431
      W1            N/A         N/A      N/A            N/A         N/A      N/A
      W2            N/A         N/A      N/A            N/A         N/A      N/A
      W3            N/A         N/A      N/A            N/A         N/A      N/A
      W4            N/A         N/A      N/A            N/A         N/A      N/A
      W5            N/A         N/A      N/A            N/A         N/A      N/A
      W6            N/A         N/A      N/A            N/A         N/A      N/A
    W5-T            N/A         N/A      N/A            N/A         N/A      N/A
    W6-T            N/A         N/A      N/A            N/A         N/A      N/A
    W5-D            N/A         N/A      N/A            N/A         N/A      N/A
    W6-D            N/A         N/A      N/A            N/A         N/A      N/A

## 4. GRU 상태 결합 방식

Late Fusion과 State Token은 이전 상태로 분류 후 한 번 갱신한다. State-Delta는 현재 ECG로 먼저 한 번 갱신하고 이전 상태와 차이 토큰을 사용한다.

직접 비교할 완성된 모델 조합이 아직 없다.

## 5. 환자별 분석

metrics/per_patient_metrics.csv와 figures/patient_s_recall.png 참조. S support=0인 환자는 S Recall 분포에서 제외한다.

## 6. Coverage와 공통 박동

dataset      split  original_targets  waveform_valid  evaluation_beats  coverage  total_sessions  initialized_sessions  patients  initialized_patients                                                  session_boundaries fq_removed_target_count                                                                        fq_note  oracle_initialization        input_policy  strict_causal
      A      train             69896           65632             50509  0.722631            1430                   396        43                    42 record/patient/split/FQ/nonbeat/original-order gap/waveform failure                    None F/Q are outside original N/S/V denominator; adjacent targets are never joined.                   True offline_legacy_tend          False
      A validation             14942           14043             10459  0.699973             340                    96        43                    43 record/patient/split/FQ/nonbeat/original-order gap/waveform failure                    None F/Q are outside original N/S/V denominator; adjacent targets are never joined.                   True offline_legacy_tend          False
      A       test             14988           14390             10659  0.711169             273                   113        43                    42 record/patient/split/FQ/nonbeat/original-order gap/waveform failure                    None F/Q are outside original N/S/V denominator; adjacent targets are never joined.                   True offline_legacy_tend          False
      B      train             40498           38128             29009  0.716307             881                   242        17                    17 record/patient/split/FQ/nonbeat/original-order gap/waveform failure                    None F/Q are outside original N/S/V denominator; adjacent targets are never joined.                   True offline_legacy_tend          False
      B validation              8139            7972              6979  0.857476              74                    33         4                     4 record/patient/split/FQ/nonbeat/original-order gap/waveform failure                    None F/Q are outside original N/S/V denominator; adjacent targets are never joined.                   True offline_legacy_tend          False
      B       test             49317           46389             36169  0.733398             957                   261        22                    22 record/patient/split/FQ/nonbeat/original-order gap/waveform failure                    None F/Q are outside original N/S/V denominator; adjacent targets are never joined.                   True offline_legacy_tend          False

정상 초기화 이전/초기 K박동/Window 준비/초기화 불가/파형 실패를 기록한다. F/Q는 원래 N/S/V 분모 밖이며 단절의 원인이 된다.

기존 Baseline과의 common_beat_metrics.csv는 원본 beat_id 교집합으로 다시 계산한다. 미완료 모델이 추가되면 교집합이 달라질 수 있다.

## 7. 연구 해석

단일 Seed 탐색적 결과다. A/B는 다른 환자와 클래스 분포이며 Gap 감소만으로 환자 적응 효과를 증명할 수 없다.

Baseline은 기존 Focal/RMSprop/Seq2Seq, 본 실험은 CE/AdamW/last-beat/Oracle 초기화로 학습 정책도 다르다. 개선을 State-Delta 하나의 효과로 단정하지 않는다.

Test 결과로 추가 모델/하이퍼파라미터를 선택하지 않는다. 신뢰구간이나 유의성 검정 없는 차이는 기술 통계로만 설명한다.

고정 정상 기준은 정상 박동 집합이 고정이라는 뜻이다. 학습 시 CNN 가중치가 바뀌므로 TBPTT마다 기준 임베딩을 재계산하고 상태 값만 유지한다.

입력 정책: offline_legacy_tend. offline_legacy_tend는 다음 R-peak 및 양방향 평활화를 사용하므로 엄격한 인과성을 주장하지 않는다.

실제 새 모델의 Test 결과가 없어 구조의 우열을 판단하지 않는다.
