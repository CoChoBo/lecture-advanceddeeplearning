# MIT-BIH DS2 오분류·전처리 진단 도구

## 무엇을 하는 도구인가

기존 **4차원 상대 RR 6-Vector CNN + Transformer**의 저장된 체크포인트로 DS2만 추론합니다.
모델 재학습, optimizer step, 정규화 재학습, 데이터 증강은 수행하지 않습니다.
최신 `cnn_transformer_nsv_sixvector_relative_rr_runall_fixed.ipynb`에서 모델/RR/데이터 로딩/문맥/Dataset/seed 코드를 그대로 추출해 `ecg_frozen_runtime.py`에 보존했습니다. 출처와 셀별 SHA256은 `source_manifest.json`에 있습니다.

로컬에는 실제 학교 서버의 상대 RR 체크포인트와 ECG가 없었습니다. 제공된 검증 결과와 예시 이미지는 **합성 데이터 검증**이며 실제 S 성능을 재현했다는 뜻이 아닙니다.

## Jupyter 실행

1. `ecg_diagnostic_tool.zip`을 학교 서버의 기존 `project1/`에 업로드하고 압축 해제합니다.
2. 생성된 `ecg_diagnostic_tool/ecg_diagnostic_analysis.ipynb`를 엽니다.
3. 첫 설정 셀의 PROJECT_ROOT를 확인합니다. 예: `/home/jovyan/lecture-advanceddeeplearning/project1`.
4. 체크포인트 목록을 확인합니다. 상대 RR 후보가 하나이면 자동으로 읽고, 여러 개이면 RUN_DIR 또는 CHECKPOINT를 직접 지정하세요.
5. 위에서부터 실행하면 DS2 전체 CSV와 전처리 특징, 소규모 미리보기와 비교 그림/리포트를 생성합니다.
6. 미리보기에서 라벨·R 위치·crop 표시를 확인한 뒤 **6절 RUN_FULL_PNG=True**로 실행하면 모든 평가 박동의 PNG와 ZIP을 저장합니다.

Notebook 한 개만 올리지 말고 **같은 폴더의 Python 파일도 함께** 업로드하세요. 기존 학습 파일은 수정하지 않습니다.

## Python 스크립트 실행

해당 폴더에서 Jupyter 터미널을 열어 실행합니다.

```bash
python ecg_diagnostics.py --project-root /home/jovyan/lecture-advanceddeeplearning/project1 --list-checkpoints

# 첫 실행: 전체 추론/진단, 소규모 미리보기, 비교 리포트와 부분 결과 ZIP
python ecg_diagnostics.py \
  --project-root /home/jovyan/lecture-advanceddeeplearning/project1 \
  --run-dir /실제/상대RR/결과폴더 \
  --stage preview

# 미리보기 확인 후: 모든 박동 PNG + 전체 ZIP. 같은 출력 폴더면 이어서 생성합니다.
python ecg_diagnostics.py \
  --project-root /home/jovyan/lecture-advanceddeeplearning/project1 \
  --run-dir /실제/상대RR/결과폴더 \
  --stage full --dpi 130
```

`--checkpoint /경로/best_model.pth`, `--output-dir /새/진단폴더`, `--device cuda` 또는 `cpu`, `--options-json 옵션.json`, `--no-zip`을 사용할 수 있습니다.
같은 config 내에 여러 `.pth`가 있으면 명시적 체크포인트 선택이 필요합니다. 파일 이름이나 최근 수정 시각만으로 임의 선택하지 않습니다.

기존 환경의 numpy/pandas/torch/wfdb/matplotlib/scikit-learn/Pillow를 사용합니다. 원래 학습 환경에는 필요한 패키지가 이미 사용됐으므로 자동 설치/업그레이드는 하지 않습니다.

## 필요한 기존 결과 파일

- 선택한 `.pth`와 `experiment_configuration.json`.
- `normalization.json`, `class_distribution.csv`.
- 재현 검증용 `test_predictions.csv`, `final_metrics.json`, `classification_report.csv`는 있으면 자동 대조합니다.
- 원본 `data/mitdb/`, 기존 `data/processed/mitdb_beats_aami_singlelead_0p25_0p45.npz`와 같은 이름의 `.metadata.csv`.

클래스 순서, checkpoint/config signature, RR 4차원·10past/3future median 정의, DS1−201/DS2, 검증 115/116/220/223, train-only 정규화 출처를 검사합니다.
실제 config가 이 구현과 다르면 수치를 맞춰 재구현하지 않고 중단합니다.

## 결과 위치와 구조

기본: `project1/ecg_diagnostic_results/<선택한 실험 폴더명>/`.
기존 실험 폴더 밖의 새로운 경로이며 체크포인트/원본을 수정하지 않습니다.

```text
all_predictions.csv
class_metrics.csv / confusion_matrix.csv / metrics.json
record_metrics.csv / error_type_counts.csv
preprocessing_diagnostics.csv
representative_samples.csv / preprocessing_review_candidates.csv
tag_error_relationship.csv / tag_rates_by_error_type.csv
diagnostic_summary.md
png_manifest.csv                         # 전체 생성 후
individual_png/<9가지 유형>/<record>_<rpeak>_TrueX_PredY.png
preview_png/                            # 소규모 시각 검증용; 전체 PNG와 구분
comparison_png/
  waveform_comparisons/                  # 요청한 3가지 파형 비교
  rr_analysis/                          # RR 분포, 상대 RR, S 산점도
  confidence_analysis/
  preprocessing_analysis/
  confusion_matrix/                     # 전체 혼동행렬, 레코드별 S recall/F1
report/
  analysis_metadata.json / reference_validation.json
  preview_validation.json / png_validation.json
  s_class_analysis.md / s_outcome_summary.csv / column_definitions.json
runtime_cache/                          # 원래 전처리 코드의 별도 재구성 결과; ZIP에는 제외
```

ZIP은 결과 폴더 옆 `<실험명>.zip`에 저장합니다. preview 단계 ZIP은 부분 결과이며, full 단계에서 전체 결과로 갱신합니다.

## 실제 모델 입력과 사후 특징 구분

- `all_predictions.csv`: 원래 record/patient/R 위치/annotation/정답/예측/확률, crop 범위, 5개 문맥의 R·정답, 실제 RR 입력.
- `RR_prev`, `RR_next`: 정규화 전 초 단위 값. relative 두 열은 정규화 전 비율.
- `model_input_*_zscore`: 실제 중앙 박동 RR 입력값. `model_rr_context_zscore_json`: 5×4 실제 입력값 전체.
- `local_RR_reference`: 상대 RR 생성에 사용한 원래 median이며 별도 직접 입력 차원은 아닙니다.
- `preprocessing_diagnostics.csv`: 경계 기울기·crop 외부 활동·scale-corrected 차이·FFT 보조 수치·후보 태그. **모델 입력이 아닙니다.**
- pre-R 최대 기울기 위치와 crop 시작점까지 거리도 기록합니다. 이는 파형 활동 위치 지표이며 P파 위치가 아닙니다.
- 문맥 정답은 사후 표시용입니다. median 계산과 추론에 정답 라벨을 사용하지 않습니다.

Panel A는 원본 시간/물리 진폭, B는 실제 정규화 입력, C는 inverse z-score로 물리 단위를 맞춘 비교와 실제 z-score 보조축, D는 5박동과 RR, E는 예측 확률입니다.
실제 코드에 없는 ECG 필터는 추가하지 않았습니다. 원래 전처리에서 존재하는 차이가 있으면 물리 단위 복원 후 차이로 표시합니다.

## 후보 태그 기준

`DiagnosticOptions` 또는 JSON으로 변경할 수 있습니다. 기본값:

| 태그 | 탐색용 기준 |
|---|---|
| crop_boundary_activity | 경계 35ms derivative RMS / crop derivative RMS > 2.0, 또는 경계 범위 / crop 범위 > 0.25 |
| possible_pre/post_R_information_loss | crop 앞/뒤 0.20초 진폭 범위 / crop 진폭 범위 > 0.25 |
| possible_P_wave_truncation | pre-R 외부 활동 후보이며 그 확장 구간에 다른 공식 R 주석이 없음 |
| preprocessing_distortion_candidate | inverse-z NRMSE > 0.03 또는 상관계수 < 0.98 |
| RR_outlier | raw 상대 RR 중 하나라도 < 0.65 또는 > 1.50 |
| low_prediction_confidence | 최대 softmax < 0.60 |
| high_confidence_misclassification | 오분류이며 최대 softmax >= 0.90 |

**P파/T파 검출기는 없습니다.** P_wave_detected는 미정(null)이며, P_wave_detection_performed=False입니다.
pre-R 외부 활동은 이전 T파·다른 박동·잡음일 수도 있습니다. 태그나 통계적 연관성만으로 P파 누락 또는 S 오분류의 원인을 확정하지 않습니다.
주변 R이 crop 안/근처/확장 구간에 있는지도 함께 기록합니다. PSD는 252샘플의 거친 주파수 해상도이므로 필터의 존재를 입증하지 않습니다.

## 재개와 검증

- 원본 파일/체크포인트/설정/정규화/코드/DPI/후보 임계값의 fingerprint를 저장합니다.
- 같은 경로와 설정으로 재실행하면 확률 CSV와 진단 CSV를 재사용합니다.
- PNG 파일의 손상뿐 아니라 내장된 SampleID/분석 fingerprint를 검사해 다른 샘플·실험 이미지가 섞이지 않도록 합니다.
- 누락·손상 PNG만 다시 생성합니다. 전체 완료 시 CSV–PNG 1:1, 추가 파일 여부와 원본/가중치 불변을 검사합니다.
- source hash/설정이 달라지면 기존 결과를 섞지 않고 새 output_dir을 요구합니다.
- 전체 PNG는 수만 장일 수 있습니다. 미리보기에서 실제 속도와 크기를 측정해 예상 시간/용량을 출력합니다. ZIP용 추가 공간도 고려하세요.

기존 예측과 다르면 `reference_prediction_differences.csv`와 `report/reference_validation.json`에 기록하고 기본적으로 중단합니다.
참고 S P/R/F1 0.1567/0.2200/0.1830은 근사 비교로만 기록하며 강제로 맞추지 않습니다.
원래 예측 파일이 없으면 박동별 재현은 미확인으로 보고합니다. 저장된 지표만 일치한다고 박동별 일치를 주장하지 않습니다.

## 검증 범위

`validation_artifacts/validation_results.json`은 합성 WFDB 43개 레코드와 고정 테스트 체크포인트를 사용한 결과입니다.
DS2 66개 박동에 대해 전체 PNG·ZIP, 정답/주석/crop 대응, 기준 예측/지표 재현, 모델 불변, 9개 유형(빈 유형 포함), 65개 PNG 재사용+손상 1개 복구를 검사했습니다.
`SYNTHETIC_S_to_N_example.png`는 파형 레이아웃 검증용이며 실제 MIT-BIH 환자의 파형이 아닙니다.
실제 서버 체크포인트·원본 ECG에 대한 검증과 임상적 해석은 이 도구를 서버에서 실행한 후 확인해야 합니다.
