# Xia CNN + Transformer reproduction specification

Source: Yong Xia et al., Biomedical Signal Processing and Control 86 (2023), 105271, DOI 10.1016/j.bspc.2023.105271. Read from the user-provided 15-page PDF, including rendered Figures 2/3/5 and Table 3. Page numbers below refer to printed PDF pages. The PDF SHA256 is recorded in paper_source.json.

| Item | Source | Implementation |
|---|---|---|
| Lead II | Section 2.1, p2 | Phase1 MLII by actual channel name, including reversed 114 |
| Previous/current T-end interval; resize 280 | Section 3.1, p3; Fig2 p4 | split-local tangent delineation and linear interpolation (choices documented separately) |
| Previous RR only | Section 4.1 p8 | one RR scalar, seconds (unit is a choice) |
| 5 convolutions, 16 filters, kernel2, stride1 | Section3.2.1 p3-4; Fig3 p5 | five shared Conv1d layers; no BN, residual CNN or extra blocks |
| 4 max pools kernel2 stride2, last conv unpooled | Same | SAME geometry with ceil pools |
| CNN embedding 288 | Same | 18 x 16 flattened, length-major |
| Sinusoidal positions | Eq4/5 p7 | 289 dimensions including last odd sine dimension |
| Eight-head attention and projections | Eq6-11 p7, Fig5 p6 | Q/K/V learned projections; 8 heads x 37 (choice); output back to 289 |
| One encoder, FF intermediate32, ReLU | Section4.1 and Table3 p8; Eq12-13 p7 | post-norm residual attention; FF 289->32->289; dropout after FF output |
| Seq2seq prediction | Section3.4 p7 | shared Linear(289,3) per beat; softmax during probability evaluation |
| Focal alpha=.25, gamma=2 | Eq14/15 p7 | classwise complement formula; masked class-sum then valid-token mean |
| RMSprop, 300 epochs, L15, stride3, batch16 | Section4.1 and Table3 p8 | matching named values; no scheduler, early stopping, extra loss, augmentation, DAE or pretraining |

## CNN shape trace (per B x 15 beats)

Input: (B*15,1,280). Conv1: (B*15,16,280), pool1: (B*15,16,140). Conv2: (B*15,16,140), pool2: (B*15,16,70). Conv3: (B*15,16,70), pool3: (B*15,16,35). Conv4: (B*15,16,35), pool4: (B*15,16,18). Conv5: (B*15,16,18). Flatten: (B,15,288). RR concat and encoder: (B,15,289). Classifier: (B,15,3).

Shapes are asserted and saved from real forward passes in reports/smoke_test.json. No dimensions are inferred from fake training results.

## Loss interpretation

Paper Eq15 defines a componentwise p_t = y*p + (1-y)*(1-p). We apply its Eq14 to each of three softmax components and sum class terms, then average only over valid original beat positions. The paper does not specify the reduction, so this is documented rather than claimed exact source-code equivalence. It differs from the frequently used true-class-only categorical focal implementation. Alpha is the scalar .25 for all terms, not a separate learned class weight. Padding is label -100 and is excluded before one-hot encoding; padded attention keys are masked. F/Q are barriers retained in the source annotation trace, not rejoined target rows.

## Checkpoint and evaluation protocol

No test predictions are made during training. Validation unique-beat Macro-F1 selects best.pt (ties keep the earliest). Test requires TRAINING_COMPLETE.json and matching frozen config/source/manifest/cache identities. Every final original beat is counted once, with coverage and preprocessing failures reported. Tests remain descriptive final evaluations; no threshold fitting or hyperparameter selection uses Test.

Checkpoint resume is at the last completed epoch; an interrupted partial epoch is replayed. Model, optimizer, Python/NumPy/CPU/CUDA RNG, shuffle generator, history and elapsed epoch time are restored. A and B use the same seed but independently initialize and train; weights never transfer.
