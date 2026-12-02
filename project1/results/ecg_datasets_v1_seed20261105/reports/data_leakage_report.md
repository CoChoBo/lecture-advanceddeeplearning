# Data leakage report

Status: PASS

| Check | Result |
|---|---|
| source_144_files_unchanged | PASS |
| unique_common_beat_id | PASS |
| unique_common_record_rpeak | PASS |
| no_nonbeat_in_beats | PASS |
| 201_202_same_patient | PASS |
| independent_annotation_reread_alignment | PASS |
| A_intra_patient_unique_beats_across_splits | PASS |
| A_intra_patient_unique_record_rpeak | PASS |
| A_intra_patient_only_NSV | PASS |
| A_intra_patient_every_original_beat_accounted | PASS |
| A_intra_patient_every_exclusion_explained | PASS |
| A_intra_patient_all_context_segments_preserve_original_adjacency | PASS |
| A_intra_patient_crop_boundary_acceptance_rejection | PASS |
| A_intra_patient_train_CSV_roundtrip | PASS |
| A_intra_patient_validation_CSV_roundtrip | PASS |
| A_intra_patient_test_CSV_roundtrip | PASS |
| B_inter_patient_unique_beats_across_splits | PASS |
| B_inter_patient_unique_record_rpeak | PASS |
| B_inter_patient_only_NSV | PASS |
| B_inter_patient_every_original_beat_accounted | PASS |
| B_inter_patient_every_exclusion_explained | PASS |
| B_inter_patient_all_context_segments_preserve_original_adjacency | PASS |
| B_inter_patient_crop_boundary_acceptance_rejection | PASS |
| B_inter_patient_train_CSV_roundtrip | PASS |
| B_inter_patient_validation_CSV_roundtrip | PASS |
| B_inter_patient_test_CSV_roundtrip | PASS |
| A_disjoint_signal_intervals_and_guard | PASS |
| A_manifest_matches_signal_ownership | PASS |
| B_disjoint_patients | PASS |
| B_no_201_in_any_split | PASS |
| B_test_exact_DS2 | PASS |
| B_train_validation_only_DS1_minus201 | PASS |
| B_validation_has_NSV | PASS |
| B_selection_independent_of_DS2_labels | PASS |

No crops, RR arrays or sequences were exported. Future preprocessing must call validate_context/load_crop/sequence_windows. F/Q and every non-beat event break context. Arbitrary future code that bypasses these helpers is outside this validation.

Source hashes establish before/after immutability for this run; they do not certify equality to the official PhysioNet release. No remote download occurs.
