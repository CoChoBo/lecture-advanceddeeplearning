# ECG Transformer grid search and selected CLS experiments

36 grid trainings and 6 independently initialized CLS trainings completed. Xia baseline was not a training candidate.
Training budgets can differ between grid and CLS stages (default grid: exactly 10 epochs without early stopping; CLS: maximum 100 epochs, patience 10). Paired differences therefore do not isolate the effect of CLS alone; see each experiment config and completed epoch count.
Selection used Validation only; all 42 Test evaluations were deferred until the top6 decision and CLS training were finalized.
All sequence lengths and RR configurations use the same retained original beat IDs within each dataset/split.

## Observed answers (descriptive, one seed; no causal/statistical-significance claim)

### Dataset A
1. Pure Transformer M1 mean Validation Macro-F1=0.966793. This measures observed classification, not a proof of sufficient physiological feature learning.
2. CNN3 M2 mean=0.963980; CNN5 M3 mean=0.962729.
3. Mean Validation Macro-F1 by sequence length: {10: 0.9527414869215564, 15: 0.9762599002035718}
4. Mean Validation S F1 by RR dimension: {1: 0.9021894301964984, 2: 0.9287740100765348, 3: 0.9297631551872922}
5. Best configuration by Validation: M3_SEQ15_RR2_DATASET_A_SEED42

### Dataset B
1. Pure Transformer M1 mean Validation Macro-F1=0.414345. This measures observed classification, not a proof of sufficient physiological feature learning.
2. CNN3 M2 mean=0.531987; CNN5 M3 mean=0.471609.
3. Mean Validation Macro-F1 by sequence length: {10: 0.46160837823976475, 15: 0.48368512973809874}
4. Mean Validation S F1 by RR dimension: {1: 0.2233182984683464, 2: 0.17095265565483297, 3: 0.19237824223868571}
5. Best configuration by Validation: M2_SEQ15_RR1_DATASET_B_SEED42

6. CLS paired Test Macro-F1 changes:
- M3_SEQ15_RR2_DATASET_A_SEED42: -0.004082
- M3_SEQ15_RR3_DATASET_A_SEED42: -0.012729
- M1_SEQ15_RR2_DATASET_A_SEED42: +0.010639
- M2_SEQ15_RR1_DATASET_B_SEED42: -0.002112
- M2_SEQ10_RR3_DATASET_B_SEED42: -0.003977
- M2_SEQ10_RR2_DATASET_B_SEED42: +0.016198

## Limitations and denominators
A and B have different Test patients/records/class distributions; their difference cannot be attributed solely to patient separation. A includes 201; B excludes it.
The common population excludes waveform failures, segment-edge beats and insufficient ten-interval history for every RR condition, including RR-1. Inspect input_summary.json and excluded_beats.csv. F/Q and non-beat events remain source barriers.
Model/sequence/RR group means are descriptive averages over the fixed grid, not independent replicate estimates. Top6 is selected on Validation, so its Validation performance is selection-biased. Test never selects or tunes additional models.
AMP and OOM micro-batch recovery are recorded per run. Recovery preserves effective batch16 through valid-token-weighted gradient accumulation, but different dropout draw layout/precision can change numerical trajectories.
Checkpoint timings exclude preprocessing and checkpoint writes. Specificity and paper-style one-vs-rest accuracy are separate from ordinary multiclass accuracy.
