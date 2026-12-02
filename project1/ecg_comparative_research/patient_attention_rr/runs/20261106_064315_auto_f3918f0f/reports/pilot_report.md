# M0/M1/M2 짧은 학습 보고서

Dataset B만 사용. Test는 아직 평가하지 않았다.

5epoch는 구조·손실·예측 분포·실행시간을 확인하는 단계이며 성능 우열을 확정하지 않는다.

model  epochs  mean_epoch_seconds  recent_median_epoch_seconds  best_validation_macro_f1  validation_S_f1  validation_V_f1                 prediction_counts  parameter_count  gpu_peak_allocated_MiB  completed_epochs_all_stages  maximum_remaining_training_seconds review_status
   M0       5            1.809987                     1.802923                  0.421448         0.036375         0.013412 {'N': 3169, 'S': 2977, 'V': 1173}            68739              104.124023                           10                                 0.0          PASS
   M1       5            2.977921                     3.189470                  0.410626         0.193732         0.073469   {'N': 6900, 'S': 194, 'V': 225}           117891              222.418945                           19                                 0.0          PASS
   M2       5            2.949916                     2.259812                  0.487639         0.209040         0.096774   {'N': 6956, 'S': 197, 'V': 166}           150659              222.918945                           15                                 0.0          PASS

진단: {'M0': {'status': 'PASS', 'severe': [], 'warnings': [], 'interpretation': 'Diagnostic only; a five-epoch pilot does not establish model superiority'}, 'M1': {'status': 'PASS', 'severe': [], 'warnings': [], 'interpretation': 'Diagnostic only; a five-epoch pilot does not establish model superiority'}, 'M2': {'status': 'PASS', 'severe': [], 'warnings': [], 'interpretation': 'Diagnostic only; a five-epoch pilot does not establish model superiority'}}

최근 Epoch 시간으로 계산한 세 모델 잔여 최대 예산: 0.00시간. Early Stopping으로 줄어들 수 있으며 보장 시간이 아니다.

본 학습은 Pilot을 포함해 총30epoch까지다. Pilot 5epoch를 별도로 더하지 않는다. 세 모델 모두 같은 설정이다.

사용자 본 학습 승인이 반영되어 진단 PASS이면 자동으로 계속한다.
