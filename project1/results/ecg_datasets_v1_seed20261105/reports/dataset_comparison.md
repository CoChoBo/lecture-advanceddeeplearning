# Dataset comparison

| Dataset | Split | Patients | N | S | V | Total |
|---|---|---|---|---|---|---|
| A_intra_patient | train | 43 | 63129 | 1943 | 4824 | 69896 |
| A_intra_patient | validation | 43 | 13491 | 369 | 1082 | 14942 |
| A_intra_patient | test | 43 | 13428 | 462 | 1098 | 14988 |
| B_inter_patient | train | 17 | 36615 | 519 | 3364 | 40498 |
| B_inter_patient | validation | 4 | 7616 | 297 | 226 | 8139 |
| B_inter_patient | test | 22 | 44259 | 1837 | 3221 | 49317 |

Common records: 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 111, 112, 113, 114, 115, 116, 117, 118, 119, 121, 122, 123, 124, 200, 201, 202, 203, 205, 207, 208, 209, 210, 212, 213, 214, 215, 217, 219, 220, 221, 222, 223, 228, 230, 231, 232, 233, 234

B validation patients: patient_115, patient_118, patient_207, patient_220

A: per-record chronological target-count 70/85 percentile midpoint boundaries; guard on each side. Intra-patient temporal split, NOT beat-level random split.
B: DS1 minus 201 train/validation, DS2 test. 201/202 share a patient. A retains 201, so the A/B record populations differ.
MLII is selected by header name, including reversed channels in 114. Missing MLII records remain indexed but are excluded. Paced records 102/104/107/217 are excluded from both datasets.
Per-split excluded counts cover only the owned intervals. Guard gaps and excluded records have no split. Dataset-level exclusion totals are repeated per row; do not sum them across splits.

A train records: 100, 101, 103, 105, 106, 108, 109, 111, 112, 113, 114, 115, 116, 117, 118, 119, 121, 122, 123, 124, 200, 201, 202, 203, 205, 207, 208, 209, 210, 212, 213, 214, 215, 219, 220, 221, 222, 223, 228, 230, 231, 232, 233, 234

A validation records: 100, 101, 103, 105, 106, 108, 109, 111, 112, 113, 114, 115, 116, 117, 118, 119, 121, 122, 123, 124, 200, 201, 202, 203, 205, 207, 208, 209, 210, 212, 213, 214, 215, 219, 220, 221, 222, 223, 228, 230, 231, 232, 233, 234

A test records: 100, 101, 103, 105, 106, 108, 109, 111, 112, 113, 114, 115, 116, 117, 118, 119, 121, 122, 123, 124, 200, 201, 202, 203, 205, 207, 208, 209, 210, 212, 213, 214, 215, 219, 220, 221, 222, 223, 228, 230, 231, 232, 233, 234

A exclusions: {"no_MLII": 4416, "paced_record": 4345, "non_target_beat": 818, "guard_gap": 89}

B train records: 101, 106, 108, 109, 112, 114, 116, 119, 122, 124, 203, 205, 208, 209, 215, 223, 230

B validation records: 115, 118, 207, 220

B test records: 100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234

B exclusions: {"no_MLII": 4416, "paced_record": 4345, "same_patient_as_test_202": 1963, "non_target_beat": 816}
