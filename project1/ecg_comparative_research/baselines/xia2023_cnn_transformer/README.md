# Xia 2023 A/B Baseline — 서버 실행

**단일 파일 `Xia2023_AB_Baselines.ipynb`만 업로드하세요. 압축을 풀거나 다른 Python 파일을 함께 올릴 필요가 없습니다.** 첫 셀이 포함된 소스를 새 Baseline 폴더에 만듭니다. 기존 파일이 같은 내용이면 재사용하고 다르면 덮어쓰지 않고 중단합니다.

## 실행 순서

1. Notebook을 학교 서버의 `project1/`에 올려 엽니다.
2. 첫 셀의 `PROJECT_DIR`, `PHASE1_DIR`, `BASELINE_DIR`는 자동 탐색이 가능하면 None으로 둡니다. Phase1 기본 경로는 `results/ecg_datasets_v1_seed20261105/` 또는 완료 표시가 있는 `ecg_comparative_research/`입니다. 여러 후보가 있으면 PHASE1_DIR를 직접 지정합니다. 기존 Dataset 폴더는 이동하거나 수정하지 않습니다.
3. 기존 진단 작업과 별도의 Python 커널을 사용하고 CUDA 지원 PyTorch를 준비하세요. 설치는 자동으로 실행하지 않습니다. requirements.txt는 첫 셀 실행 시 Baseline 폴더에 생성됩니다. PyTorch CUDA 설치는 서버 CUDA/드라이버에 맞춰 https://pytorch.org/get-started/locally/ 에서 선택하세요. 나머지는 별도 커널에서 `%pip install numpy pandas scipy wfdb matplotlib`로 설치할 수 있습니다.
4. **셀 1:** 코드 설치, Phase1 무결성/누수/경로/클래스 및 GPU 상태 확인. Manifest/검증/원본 해시가 없거나 불일치하면 중단합니다.
5. **셀 2:** A/B에 동일한 T-end 전처리, 280샘플·이전 RR, 15박동 Window 생성 및 실제 입력 한 배치씩 Forward/Backward Smoke Test. 학습 체크포인트를 만들지 않습니다. 전처리 유효/실패 박동 수와 정확한 학습 Window 수가 출력됩니다.
6. **셀 3:** Train A. `RUN_TRAIN_A=True`로 변경한 뒤 실행합니다. 중단 후에는 `RESUME_A=True`로 바꿉니다.
7. **셀 4:** Train B. `RUN_TRAIN_B=True`로 변경한 뒤 실행합니다. A와 B를 서로 다른 Notebook에서 동시에 시작하지 마세요. 동일 Notebook은 순차 실행합니다.
8. **셀 5/6:** 각각 `RUN_EVALUATE_A=True`, `RUN_EVALUATE_B=True`로 바꿔 완료된 모델을 최종 평가합니다. 학습 완료 표시와 고정된 Best 체크포인트가 없으면 평가하지 않습니다.
9. **셀 7:** 두 최종 평가가 완료된 후 비교표와 6종 그림을 생성합니다.

기본 Run All은 전체 학습이나 Test 평가를 자동으로 시작하지 않습니다. 스위치를 직접 켜는 것이 해당 작업의 실행 선택입니다. 학습 기본값은 A/B 모두 300 epoch입니다. 빠른 확인은 셀 2로 충분합니다. 임의로 epoch를 줄인 결과를 논문 Baseline 최종 결과라고 보고하지 마세요.

## 저장 경로

`project1/ecg_comparative_research/baselines/xia2023_cnn_transformer/`

- `model.py`, `preprocessing.py`, `dataset.py`, `train.py`, `evaluate.py`, `report.py`, `utils.py`
- `config.json`, `paper_source.json`, `reproduction_spec.md`, `reproduction_deviations.md`
- `cache/A|B/train|validation|test/`: waves.npy/rr.npy/labels.npy/windows.npy, input_manifest.csv, excluded_preprocessing.csv, summary.json, COMPLETE.json
- `experiments/intra_patient|inter_patient/`: 固定 config.json, best.pt, last.pt, training_history.csv, resources_at_start.json, TRAINING_COMPLETE.json
- `experiments/.../evaluation/`: metrics.json, per_class_metrics.csv, per_record_metrics.csv, confusion_matrix.csv, beat_predictions.csv, COMPLETE.json
- `reports/`: preflight.json, preprocessing_summary.json, smoke_test.json, baseline_comparison.csv/md, figures/

전처리/실험이 부분 실패했거나 코드를 바꿨다면 새 BASELINE_DIR를 사용하세요. 단, 학습 중단은 동일 config에서 Resume 가능합니다. 캐시는 파일 해시를 확인해 재사용합니다. 학습은 마지막 완료 epoch부터 복원하고 중단된 부분 epoch는 다시 실행합니다. GPU/다른 프로세스를 종료하지 않습니다.

## 결과 해석

논문의 주요 구조는 일치하지만 세부 구현은 완전히 특정되지 않습니다. T-end 검출·보간·RR 단위·CNN ReLU·Attention head_dim·Dropout/LR/Focal reduction·tail padding 선택은 reproduction_deviations.md에 명시했습니다. 논문과 완전히 동일한 구현이라고 주장하지 않습니다. 기본 모델 파라미터 수는 실제 CPU Forward/Backward에서 **366,356**으로 확인했습니다.

특히 T-end 휴리스틱의 유효 박동 수를 반드시 확인하세요. 실패 박동을 고정 R crop으로 대체하지 않습니다. 평가 분모는 성공적으로 전처리된 원본 박동이며 Coverage와 클래스별 제외를 함께 보고합니다. A/B의 환자·레코드·Test 분포가 다르므로 성능 차이를 환자 분리만의 인과 효과라고 해석하지 않습니다.

실제 학습 샘플 수·GPU 메모리·학습 시간·Test 성능은 로컬 요약 CSV로 계산할 수 없습니다. 서버 실행 후 reports와 실험 폴더에 실측값으로 저장됩니다. 이 배포에서 수행한 검증은 **CPU 합성 WFDB** 전체 파이프라인, Shape/Mask/수식 검사, A/B 독립 초기화, 중단·Resume의 정확한 가중치 재현, 기존 Phase1 파일 보존 검사입니다. 실제 MIT-BIH 학습/GPU Smoke Test를 했다고 주장하지 않습니다.
