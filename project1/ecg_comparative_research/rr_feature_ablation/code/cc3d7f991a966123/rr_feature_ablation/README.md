# RR 특징 비교: R0 / R1 / R2

서버 `project1/`에 **ECG_RR_Feature_Ablation.py 하나만 업로드**하고 JupyterLab Terminal에서 실행:

```bash
python -u ECG_RR_Feature_Ablation.py
```

기존 MIT-BIH 원본, Phase1 Manifest, Xia의 검증된 B 파형 캐시가 필요하다. 원본과 기존 결과는 수정하지 않는다. Dataset B만 사용한다.

기본값은 prepare/smoke/pilot/train/evaluate/report/training_authorized 모두 true다. 검증 → 실제 배치 Smoke → 모델별 3 Epoch → 진단 PASS 시 총 30 Epoch까지 계속 → Validation Best로 Test → 보고서 순이다. 3 Epoch는 총30에 포함된다. 심각한 클래스 붕괴, 저장 오류, 데이터 검증 실패는 중단하며 오류를 숨기지 않는다. 다른 GPU 작업이 발견되면 실행을 거부하고 어떤 프로세스도 종료하지 않는다.

결과: `ecg_comparative_research/rr_feature_ablation/runs/<RunID>/`. `LATEST_RUN.json`이 최근 경로를 가리킨다. 같은 명령을 다시 실행하면 동일 설정·소스·환경의 중단된 실행을 재개한다. 새 실행은 `--new-run`. Epoch 체크포인트는 권한 문제가 있었던 이름을 피한 `model_weights/`에 저장한다.

R0 = [현재/직전 RR, 현재/초기 정상 RR], R1 = [현재 RR(초), R0], R2 = [정상 RR로 나눈 과거부터 현재까지 RR 5개, R0]. 모든 모델은 같은 세션과 대상 beat_id를 사용한다. 정상 RR은 초기 연속 N5개 사이의 네 RR 중앙값이다. 임베딩 형태는 기존 M1 그대로, 첫 Linear 입력만 514/515/519다. 모델 파라미터는 각각117891/118019/118531개다. R0는 기존 M1 초기 가중치와 연산이 동일하며 공정 비교를 위해 세 모델 모두 처음부터 학습한다.

Train-only clipping quantiles .001/.999. 공통 상대 RR은 기존 M1 정책 그대로, 절대 RR은 초 단위로 clipping만 한다. 과거 네 normalized RR은 Train에서 모든 lag를 합친 quantile로 clipping, 현재 normalized RR은 공통 normal-ratio와 같은 변환을 적용한다. R2의 현재 normalized RR과 normal ratio 중복은 의도적이다. 정상 임베딩은 Train Forward마다 최신 CNN으로 계산하며 detach하지 않는다. 기존 M1 MLP에는 Dropout이 없으므로 그대로 유지한다.

기본 AdamW lr3e-4 WD1e-4, 배치128, 가중 CE(Train inverse frequency), clip1, Seed42, FP32, 최대30/patience7. CNN과 출력층 초기값은 동일하다. 첫 Linear는 차원이 달라 동일 Seed지만 완전히 동일한 가중치 행렬은 아니다.

보고서 `reports/comparison_summary.html`, `.md`, `.csv`; split counts/coverage, 환자별 S 지표, RR 분포, R0 대비 바뀐 예측 CSV, ROC/PR·OvR·macro/micro/weighted 지표 및 Confusion Matrix도 저장한다. 결과가 없는 항목은 N/A다. Test로 모델을 선택하지 않으며 Validation 선정 모델은 별도 JSON으로 기록한다. 여러 차례 Test를 본 후속 실험이므로 탐색적 연구로 해석한다. Oracle 정상 초기화와 기존 오프라인 T-wave 전처리의 한계도 유지된다.

```bash
# 점검만
python ECG_RR_Feature_Ablation.py --inspect
# 설정 보기
python ECG_RR_Feature_Ablation.py --print-config
# 실행 파일 안의 전체 소스 추출
python ECG_RR_Feature_Ablation.py --export-source rr_ablation_source
```

requirements.txt는 추출한 소스 폴더에 포함된다. 이미 동작하는 학교 서버의 PyTorch/CUDA 환경을 불필요하게 재설치하지 않는다.
