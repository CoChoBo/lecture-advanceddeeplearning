# Xia 2023 baseline comparison

| Metric | Intra-patient | Inter-patient |
|---|---|---|
| Multiclass Accuracy | 0.969284 | 0.932355 |
| Macro-F1 | 0.849599 | 0.609046 |
| N F1 | 0.984380 | 0.963486 |
| S Precision | 0.781609 | 0.175649 |
| S Recall | 0.611236 | 0.050488 |
| S F1 | 0.686003 | 0.078431 |
| V F1 | 0.878415 | 0.785220 |
| Training Time (s) | 2677.621867 | 1701.980385 |
| Inference Time (s) | 0.202870 | 0.405265 |
| Mean one-vs-rest Accuracy | 0.979523 | 0.954903 |
| Test coverage | 0.960101 | 0.940629 |

## Interpretation and denominators
A and B have different Test records/patients/class distributions. A includes 201 and B excludes it. Differences cannot be attributed solely to patient separation.
Metrics count each successfully preprocessed original target beat once. Coverage and exclusions must accompany all metrics. No fabricated results or paper scores are substituted.
Multiclass accuracy is trace(confusion matrix)/total. Paper Eq19 is one-vs-rest accuracy; its class mean is reported separately.
Training time sums train+validation epoch wall time, excluding preprocessing and checkpoint writes. Inference wall time includes batched data loading, transfers, forward passes and probability aggregation; excludes loading weights/preprocessing and metrics computation.

## S-class analysis
Intra-patient: S support=445, precision=0.781609, recall=0.611236, F1=0.686003. S predicted as N=141, S predicted as V=32, N/V predicted as S=76.
Inter-patient: S support=1743, precision=0.175649, recall=0.050488, F1=0.078431. S predicted as N=1642, S predicted as V=13, N/V predicted as S=413.

## Effective inputs

| Dataset | Split | Phase1 targets | Valid unique beats | Windows | Excluded | Coverage |
|---|---|---|---|---|---|---|
| A | train | 69896 | 65632 | 19389 | 4264 | 0.938995 |
| A | validation | 14942 | 14043 | 1144 | 899 | 0.939834 |
| A | test | 14988 | 14390 | 1114 | 598 | 0.960101 |
| B | train | 40498 | 38128 | 11134 | 2370 | 0.941479 |
| B | validation | 8139 | 7972 | 576 | 167 | 0.979482 |
| B | test | 49317 | 46389 | 3665 | 2928 | 0.940629 |

Per-split original class/patient/record counts are stored in preflight.json; exclusions and retained IDs in cache/<A|B>/<split>/.
