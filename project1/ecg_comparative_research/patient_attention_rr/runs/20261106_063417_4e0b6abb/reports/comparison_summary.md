# 환자 정상 기준 M0/M1/M2 비교

Dataset B만 사용. M0=CNN+두 상대 RR(형태 기준 없음), M1=Mean Prototype, M2=현재 Query가 선택하는 정상 기준 가중합.

model  status  accuracy  macro_f1  weighted_f1  S_precision  S_recall  S_f1  V_f1  total  coverage
   M0 NOT_RUN       N/A       N/A          N/A          N/A       N/A   N/A   N/A    N/A       N/A
   M1 NOT_RUN       N/A       N/A          N/A          N/A       N/A   N/A   N/A    N/A       N/A
   M2 NOT_RUN       N/A       N/A          N/A          N/A       N/A   N/A   N/A    N/A       N/A

## 전체 평가 및 Coverage

{'train': {'original_targets': 40498, 'cached_beats': 38128, 'evaluation_beats': 31722, 'coverage': 0.7832979406390439, 'classes': {'N': 30606, 'S': 195, 'V': 921}, 'total_sessions': 881, 'initialized_sessions': 350, 'original_patients': 17, 'initialized_patients': 17, 'excluded_reasons': {'no_consecutive_five_N': 4098, 'legacy_waveform_failure': 2370, 'oracle_initial_five_N': 1750, 'before_oracle_initialization': 438, 'no_post_initialization_target': 120}, 'oracle_initialization': True, 'classification_time': 'after current beat observation', 'strict_online_causality': False, 'no_temporal_window': True, 'reference_policy': 'fixed first five consecutive normal waveforms per continuous session', 'RR_policy': 'two relative ratios, Train-only quantile clipping'}, 'validation': {'original_targets': 8139, 'cached_beats': 7972, 'evaluation_beats': 7319, 'coverage': 0.8992505221771716, 'classes': {'N': 7142, 'S': 157, 'V': 20}, 'total_sessions': 74, 'initialized_sessions': 44, 'original_patients': 4, 'initialized_patients': 4, 'excluded_reasons': {'no_consecutive_five_N': 405, 'oracle_initial_five_N': 220, 'legacy_waveform_failure': 167, 'before_oracle_initialization': 23, 'no_post_initialization_target': 5}, 'oracle_initialization': True, 'classification_time': 'after current beat observation', 'strict_online_causality': False, 'no_temporal_window': True, 'reference_policy': 'fixed first five consecutive normal waveforms per continuous session', 'RR_policy': 'two relative ratios, Train-only quantile clipping'}, 'test': {'original_targets': 49317, 'cached_beats': 46389, 'evaluation_beats': 39225, 'coverage': 0.7953646815499726, 'classes': {'N': 37117, 'S': 527, 'V': 1581}, 'total_sessions': 957, 'initialized_sessions': 426, 'original_patients': 22, 'initialized_patients': 22, 'excluded_reasons': {'no_consecutive_five_N': 3642, 'legacy_waveform_failure': 2928, 'oracle_initial_five_N': 2130, 'before_oracle_initialization': 1224, 'no_post_initialization_target': 168}, 'oracle_initialization': True, 'classification_time': 'after current beat observation', 'strict_online_causality': False, 'no_temporal_window': True, 'reference_policy': 'fixed first five consecutive normal waveforms per continuous session', 'RR_policy': 'two relative ratios, Train-only quantile clipping'}}

## 동일 원본 beat_id 교집합

공통 박동 비교가 아직 불가능하므로 직접 개선을 주장하지 않는다.

## 구조 및 해석

CNN3와 MLP 출력층의 초기값은 세 모델에서 동일하다. M0는130→128→3, M1/M2는514→128→3이며 M1/M2의 전체 MLP 초기값도 동일하다. Seed42/배치/Train 가중 CE/예산은 공통이다. M2는 M1보다 Q/K 파라미터32768개가 추가된다.

M2은4-head Q/K softmax의 head 평균으로 원래 정상 임베딩을 가중합한다. V/O projection은 사용하지 않아 비교 공간과 dead parameter 문제를 피한다. dropout0.1은 projected Q/K에 적용하여 정상 가중치의 합을1로 유지한다.

Oracle: 세션 첫 연속정상5개 정답을 사용한다. 초기5개와 그 이전은 제외하며 이후 모든 유효 N/S/V를 독립 분류한다. 정상파형은 고정하되 Train은 매 Forward 최신 CNN으로 인코딩, Eval만 동일 가중치 pass 안에서 캐싱한다. M0도 정상 RR과 같은 평가 집합을 위해 초기 정상 구간을 사용하므로 완전히 비개인화된 모델은 아니다.

RR 입력은 RR_t/(RR_(t-1)+eps), RR_t/(초기5개 사이4RR 중앙값+eps)이다. Train의0.1/99.9분위로만 클리핑 기준을 정한다. 절대 RR은 추적용 metadata일 뿐 모델 입력이 아니다.

Train-only RR clipping: {'fitted_split': 'train', 'fitted_beats': 31722, 'epsilon_seconds': 1e-06, 'quantiles': [0.001, 0.999], 'normal_RR': 'median of four intervals strictly between the initial five N beats', 'features': ['RR_ratio_prev', 'RR_ratio_normal'], 'lower': [0.4002341366501302, 0.4256990893656816], 'upper': [2.852269847610226, 2.114804097564331], 'train_raw_ratios_sha256': 'e18b59ca31a815a1b37daf06baa7631c5d23668762e1bd802fe8310aec648a6d', 'train_ids_sha256': '97018aba1da220da16a785c94cb2b8c3134bdb82e72a3924a9d3043c8061b4e0'}

기존 T-wave280점 입력 유지. 관측구간 종료 후 분류이며 다음 박동 ECG/RR_next를 추가 입력하지 않는다. 기존 delineation의 다음 R-peak/양방향 평활화 때문에 엄격한 온라인 인과성을 주장하지 않는다.

## Attention 탐색 분석

Test 완료 후 M2 attention_analysis.csv에 가중치/Entropy/거리 저장.

Attention은 정상/비정상 확률이나 의학적 이상 점수가 아니다. Softmax는 다섯 기준 사이의 상대 가중치다. 클래스별 Entropy/거리는 탐색적으로만 해석한다.

## 제한

단일 Seed, Oracle 정상 초기화, Coverage 변화, 추가 파라미터 효과가 있다. M2 우위가 나타나더라도 더 큰 파라미터 수/선택편향/개별 환자 분포를 고려한다. 기존 Baseline/Grid와는 Loss/예산/평가 집합이 달라 full/common 평가를 구분한다. Test로 추가 구조나 하이퍼파라미터를 선택하지 않는다.

아직 M0/M1/M2 최종 Test가 모두 없어 성능 우열을 판단하지 않는다.
