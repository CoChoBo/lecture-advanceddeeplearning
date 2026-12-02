# ECG Transformer 54 + 6 연구 자동화

## 실행: Notebook 저장 오류를 피하는 기본 방식

`ECG_Transformer_GridSearch.py` **한 파일만** 학교 JupyterLab의 `project1/`에 업로드합니다. 압축 해제는 없습니다. JupyterLab Launcher에서 **Terminal**을 열고 다음을 실행합니다.

```bash
cd ~/lecture-advanceddeeplearning/project1
python -u ECG_Transformer_GridSearch.py --prepare-only
python -u ECG_Transformer_GridSearch.py
```

첫 명령은 실제 Manifest·원본·공통 집합·모든 Shape 및 실제 Train 한 배치를 검사한 뒤 종료합니다. 두 번째는 모든 검증을 확인한 뒤 54회 -> Validation Top6 고정 -> CLS6회 -> 최종 Test60회 -> 보고서 순으로 실행합니다. 기존 Baseline GPU 학습이 끝난 뒤 실행하세요. 기본값은 다른 GPU 프로세스가 있으면 기다리도록 오류로 알리며, 종료시키지 않습니다.

중단 후 **같은 명령을 다시 실행하면** 완료된 실험은 무결성을 확인해 재사용하고 미완료 실험은 마지막 완료 epoch부터 자동 재개합니다. 학습 중단된 부분 epoch는 재실행합니다.

```bash
# 현재 진행 상태
python ECG_Transformer_GridSearch.py --status
# 경로 자동 탐색이 실패할 때
python -u ECG_Transformer_GridSearch.py --project /절대경로/project1 --phase1 /절대경로/Phase1결과폴더
# 기존 Baseline 캐시 위치가 비표준일 때
python -u ECG_Transformer_GridSearch.py --baseline-cache /절대경로/xia2023_cnn_transformer
# 첫 N개 grid만 확인하고 나중에 같은 명령에서 제한을 제거해 이어가기
python -u ECG_Transformer_GridSearch.py --max-grid-runs 1
```

설정 출력: `python ECG_Transformer_GridSearch.py --print-config > grid_config.json`. 수정한 설정은 `--config grid_config.json`으로 지정합니다. 예: `amp: true`, `device: cuda:1`, `micro_batch_size: 8`, `allow_busy_gpu: true`(기존 작업 자원과 충돌할 수 있으므로 명시적으로 선택하는 경우만). 고정 실험 차원·Seed42·효과 배치16·학습 stride3은 검사합니다. 기본 max epochs300이며 변경 시 다른 연구 설정으로 별도 실행 폴더가 생깁니다. 기본 AMP는 False입니다.

터미널 창/브라우저 연결이 끊겨도 유지할 장시간 작업은 서버 정책이 허용하면 다음처럼 실행합니다. 자동으로 백그라운드 작업을 만들지는 않습니다.

```bash
nohup python -u ECG_Transformer_GridSearch.py > ecg_grid_console.log 2>&1 &
tail -f ecg_grid_console.log
```

`Forbidden`은 Notebook 파일을 웹 API로 저장하는 요청이 거부된 오류이며, Python의 checkpoint/CSV 쓰기와는 별도입니다. 이 실행기는 Notebook 자동 저장을 호출하지 않습니다. 실제 파일시스템 쓰기 권한이 없으면 Python PermissionError로 명확히 실패합니다. Notebook의 인증·권한·XSRF 문제 자체를 코드가 해결한다고 주장하지 않습니다. 기존 학습을 종료하거나 보안 검사를 끄지 않습니다.

## 저장

`project1/ecg_comparative_research/transformer_grid_search/`

- `code/<immutable-source-hash>/ecg_grid/`: 실제 실행 Python 코드와 기존 Xia 호환 코드, requirements/config/README
- `runs/<config-source-manifest-environment-hash>/`: 이번 60회 연구의 저장 루트
- `LATEST_RUN.json`: 최근 실행 경로
- 실행 루트의 `workflow.log`, `STATUS.json`, `full_config.json`, `workflow.json`
- `inputs/A|B/train|validation|test/`: 공통 대상 ID, RR, 원본 Wave 캐시 참조, 제외 목록, 해시
- `reports/input_summary.json`: 원본/공통/제외 수, N/S/V 및 길이별 Window 수
- `grid_plan_54.json`, `cls_plan_6.json`
- `experiments/<ID>/`: 고정 설정, 실제 모델 구조/파라미터 수, epoch history, status/error/OOM 로그
- `checkpoints/epoch_*.pt`, `best_checkpoint.json`, `last_checkpoint.json`: Best/Last 및 직전 정상 epoch 보관. 포인터에 실제 파일명과 SHA256 포함
- 각 실험의 `validation/`, `test/`: 원본 박동별 확률/예측, 지표, Classification Report, Confusion Matrix, 레코드별 지표
- `reports/grid_results_54.csv`, `ranking_A.csv`, `ranking_B.csv`, `selected_top6.csv/json`, `cls_results_6.csv`, `cls_comparison.csv`, `research_summary.md`, `figures/`

미실행은 NOT_STARTED, 실패는 FAILED/OOM/INTERRUPTED로 기록합니다. 54개가 모두 완료되지 않으면 Top6을 고르지 않습니다. 6개 CLS까지 완료되지 않으면 최종 Test를 평가하지 않습니다. 중간 CSV에는 실패/대기 행을 포함하고, 없는 성능을 만들어 채우지 않습니다. 최종 COMPLETE는 모든 단계와 마지막 원본 검증까지 끝난 경우만 생성합니다.

## 모델

모든 모델은 intra Transformer 1층 + inter Transformer 1층, d_model128/head8/FF256/dropout.1/ReLU/post-LN/sinusoidal PE입니다. 박동 특징은 mean pooling. RR과 concat한 129/130/131차원을 학습 가능한 Linear로128에 projection합니다. 각 박동은 공유 classifier로 N/S/V를 예측합니다.

| 모델 | Conv1d 채널 | kernel/stride/padding | Pool 위치 | 박동 내부 토큰 수 |
|---|---|---|---|---|
| M1 | 없음; 1->128 sample Linear | 해당 없음 | 없음 | 280 |
| M2 | 1->32->64->128 | 5/1/2, 각 Conv 후 ReLU | Conv1,2 후 MaxPool2/stride2 | 70 |
| M3 | 1->16->32->64->96->128 | 5/1/2, 각 Conv 후 ReLU | Conv1,2,4 후 MaxPool2/stride2 | 35 |

CLS는 **inter** Transformer 앞에만 추가합니다. `[CLS,B1,...,Bn]`의 출력에서 각 `[Hi,C]`를 concat하여 Linear256->3으로 분류합니다. CLS 전용 label/loss는 없습니다. CLS는 처음부터 새 초기화하며 parent 가중치를 로드하지 않습니다. 원본 grid classifier는 Linear128->3입니다. 실제 파라미터 수/Shape는 smoke_tests와 model_catalog.csv, 각 model_structure.json에 기록합니다.

## 데이터·공통 집합

기존 Phase1 COMPLETE/개별 검사/144개 원본 해시/Manifest 해시/환자 및 구간 독립 검사를 먼저 실행합니다. B는 DS2 Test, DS1 minus201 Train/Validation을 유지하며 201/202 환자 그룹을 확인합니다. 기존 Xia Focal 함수와 번들 snapshot의 AST를 비교해 다르면 중단합니다. generic Focal CE로 대체하지 않습니다. snapshot의 Xia 모델 클래스는 호환 파일에 존재하지만 **실험 registry에 없으며 학습하지 않습니다**.

검증된 동일 T-end/280샘플 파형 캐시를 직접 참조하고 파형 배열을 다시 복제하지 않습니다. 캐시가 없으면 기존 T-end/linear interpolation 함수를 새 폴더 안에서 그대로 실행합니다. 기존 split이나 Baseline 파일은 변경하지 않습니다. 캐시 설정이 다르면 이유를 로그로 남기고 재사용하지 않습니다.

RR은 원본 R sample/fs에서 계산합니다. 현재 R을 R_i라 할 때 RR_prev=(R_i-R_{i-1})/fs, RR_next=(R_{i+1}-R_i)/fs, mean10=(R_i-R_{i-10})/(10fs)입니다. 즉 mean10은 현재 R에서 끝나는 직전 10개 실제 RR 간격의 평균입니다. 상대 RR/정상 기준선은 추가하지 않습니다. 직전10개가 없거나 다음 R이 같은 원본 continuity segment/record/patient/split에 없으면 제외합니다. F/Q 및 비박동 이벤트는 기존 문맥 barrier를 그대로 유지합니다. Wave 실패도 Sequence 문맥을 끊습니다. RR 참조는 Wave 성공 여부와 무관하게 유효한 원본 R을 사용하되, 원본 barrier를 넘지 않습니다.

RR-1/2도 RR-3과 **동일한 공통 대상**을 사용합니다. 이는 RR-1만 더 많은 초기 박동을 갖는 비교를 피하기 위한 명시적 선택입니다. 공통 집합은 기존 split의 부분집합이며 split 변경이 아닙니다. 학습에도 같은 자격 조건을 적용합니다. 5/10/15 길이는 짧은 구간과 마지막 구간에 zero padding/mask를 사용해 동일 대상 ID를 모두 포함합니다. 평가 stride=sequence length로 각 원본 박동을 한 번만 예측하고, 평가기는 중복이 있다면 ID별 확률 평균 후 한 번만 집계하는 방어 로직을 갖습니다. 모델 간 원본 평가 ID 해시를 확인합니다.

## 학습·OOM·Resume

Seed42, RMSprop lr.001/alpha.9/eps1e-7, Focal scalar alpha.25/gamma2(기존 classwise complement 수식과 class-sum/token-mean 유지), 효과 배치16, ??? ??30 epochs / ?? CLS ??100 epochs, training stride3. Validation Macro-F1로 Best 선택(동점은 최초 유지). early stopping/scheduler/SMOTE/추가 Loss/환자 정상 기준선 실험은 없습니다.

기본 FP32. AMP 요청/실제 활성 여부를 설정/epoch 로그에 기록합니다. CUDA OOM이면 상태를 남기고 옵션에 따라 micro-batch를16->8->4->2->1로 줄여 중단 epoch를 재실행합니다. valid-token-weighted gradient accumulation으로 optimizer의 효과 배치는16을 유지합니다. dropout RNG 배치와 AMP 정밀도는 수치 차이를 만들 수 있으므로 실제 micro/AMP 및 OOM 이력을 반드시 함께 보고합니다. 배치1도 불가능하면 OOM 실패로 남기고 다른 grid를 진행합니다. 실패 run을 완료라고 취급하거나 제외한 채 임의로 Top6을 고르지 않습니다.

checkpoint에는 모델/optimizer/scaler/RNG/Python/NumPy/CUDA/shuffle generator/epoch/history/Best 상태가 포함됩니다. 동일 config/source/manifest/input/environment identity와 SHA가 일치해야 재사용합니다. 실행 lock으로 중복 worker를 차단합니다. 설정이나 코드가 바뀌면 별도 hashed 실행 폴더를 사용합니다.

## 선택·분석

각 Dataset의 27개 조합에서 Validation Macro-F1 -> Validation S F1 -> Validation V F1 -> ID 오름차순으로 Top3을 고정합니다. Test를 읽어 순위를 최적화하지 않습니다. 선택을 저장한 뒤 CLS6개를 학습하고, 그 후 60개 모델의 최종 Test를 평가합니다. 원본/CLS 비교는 평가 ID와 정답 순서까지 동일해야 가능합니다.

최종 보고서는 모델/시퀀스/RR별 Validation 평균 및 순위와 CLS paired deltas를 기록합니다. A/B Test 모집단 차이, 공통 집합 Coverage, 선택 편향, 단일 Seed와 OOM/AMP 차이를 명시합니다. 그룹 평균은 독립 반복 실험의 통계적 유의성 증거가 아닙니다. Test를 보고 추가 모델 선정/튜닝하지 않습니다.

## 검증 한계

배포 환경에는 실제 MIT-BIH 원본/완료된 서버 Manifest가 없으므로 로컬 테스트는 합성 데이터입니다. 실제 데이터 한 배치 학습과 GPU 검사는 서버의 prepare-only 단계에서 필수 수행하며, 통과해야 54회가 시작됩니다. 실행하지 않은 60회 결과를 미리 생성하지 않습니다. Python 터미널 실행은 Notebook 저장 팝업을 피하지만 서버의 실제 파일 권한/디스크 부족 오류까지 없애는 것은 아닙니다.


## Extended downloadable statistics
Validation and Test best-model artifacts include overall_metrics.csv, one_vs_rest_metrics.csv, classification_report.csv, per_record_extended_metrics.csv, per_patient_extended_metrics.csv, undefined_metrics.csv, normalized confusion matrices, ROC/PR curve CSVs and roc_pr_curves.png. Grid/CLS summary CSVs include all scalar overall metrics.

Metrics: multiclass accuracy; macro/micro/weighted precision, recall, F1; classwise TP/TN/FP/FN, sensitivity/specificity, PPV/NPV, FPR/FNR/FDR, prevalence, OvR accuracy, balanced accuracy, MCC; multiclass MCC and Cohen kappa; OvR ROC-AUC and average precision (AP), macro/weighted/micro summaries; multiclass log loss and Brier score. AP uses stepwise recall increments (not trapezoidal PR area). Tied thresholds are grouped. Undefined metrics are null with reasons, except legacy precision/recall/F1 zero-denominator convention remains 0 to preserve selection. Macro AUC/AP is null when any constituent is undefined. Multiclass balanced accuracy averages recall of present true classes, whose count is recorded.

One-vs-rest accuracy is not multiclass accuracy. Single-label micro precision/recall/F1 equal multiclass accuracy. These statistics are descriptive; correlated ECG beats are not treated as independent for confidence intervals or significance tests. Model selection remains Validation Macro-F1 only, with the original tie breakers. Reference definitions: https://scikit-learn.org/stable/modules/model_evaluation.html


## Storage compatibility fix
Weights are stored in `model_weights/` because the school environment rejects creation of the exact directory name `checkpoints`. Existing pointer-based checkpoint reads remain compatible. Preparation probes torch save, atomic rename, reload and cleanup for every grid experiment before training. Any runtime PermissionError stops the workflow immediately after recording the traceback. Updated source hashes create a separate run directory, preserving earlier failed attempts. Grid max30 / CLS max100 epochs and patience10 remain unchanged.


## Fast grid release (current defaults)
The active plan is 3 models x 2 lengths (10,15) x 3 RR sets x 2 datasets = 36 grid runs. Every grid run trains exactly 10 epochs without early stopping; the checkpoint with highest Validation Macro-F1 within those 10 epochs is selected. Top3 per dataset are chosen only after all36 runs complete. Six selected CLS models restart from scratch with maximum100 epochs and patience10 early stopping. Total42 trainings. Summary is grid_results_36.csv; plan is grid_plan_36.json. Earlier descriptions of54/60 and grid30 epochs describe the previous release. Previous runs are preserved in their original directories. This is short-budget exploration and may favor faster-converging architectures.
