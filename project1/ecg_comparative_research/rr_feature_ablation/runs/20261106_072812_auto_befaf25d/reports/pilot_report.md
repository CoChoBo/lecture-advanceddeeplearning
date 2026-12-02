# R0/R1/R2 짧은 학습 보고서

Dataset B만 사용. Test는 아직 평가하지 않았다.

3epoch는 구조·손실·예측 분포·실행시간을 확인하는 단계이며 성능 우열을 확정하지 않는다.

model  epochs  mean_epoch_seconds  recent_median_epoch_seconds  best_validation_macro_f1  validation_S_f1  validation_V_f1                prediction_counts  parameter_count  gpu_peak_allocated_MiB  completed_epochs_all_stages  maximum_remaining_training_seconds review_status
   R0       3            2.814516                     2.643971                  0.370797         0.105072         0.056075  {'N': 6178, 'S': 947, 'V': 194}           117891              220.439453                           19                                 0.0          PASS
   R1       3            3.003919                     3.108399                  0.389019         0.090611         0.077519 {'N': 5844, 'S': 1366, 'V': 109}           118019              220.441406                           28                                 0.0          PASS
   R2       3            2.649039                     2.649599                  0.419490         0.071217         0.052863 {'N': 5247, 'S': 1865, 'V': 207}           118531              220.449219                           28                                 0.0          PASS

진단: {'R0': {'status': 'PASS', 'severe': [], 'warnings': [], 'interpretation': 'Diagnostic only; a five-epoch pilot does not establish model superiority'}, 'R1': {'status': 'PASS', 'severe': [], 'warnings': [], 'interpretation': 'Diagnostic only; a five-epoch pilot does not establish model superiority'}, 'R2': {'status': 'PASS', 'severe': [], 'warnings': [], 'interpretation': 'Diagnostic only; a five-epoch pilot does not establish model superiority'}}

최근 Epoch 시간으로 계산한 세 모델 잔여 최대 예산: 0.00시간. Early Stopping으로 줄어들 수 있으며 보장 시간이 아니다.

본 학습은 Pilot을 포함해 총30epoch까지다. Pilot 3epoch를 별도로 더하지 않는다. 세 모델 모두 같은 설정이다.

사용자 본 학습 승인이 반영되어 진단 PASS이면 자동으로 계속한다.
