# Notebook 10c benchmark review

All requested stages (audit, features, benchmarks) completed. All 24 evaluations are verified: four baselines × two datasets × three seeds (42–44). This archive includes 36 model checkpoints (24 selection fits plus 12 VQA-RAD full-training refits), 48 validation/test prediction tables and their probability tensors.

## Verified test results

Accuracy mean ± sample SD across three training seeds. SD is in percentage points; it is not a confidence interval.

| Method | SLAKE | VQA-RAD |
|---|---:|---:|
| Frozen BERT question-only + MLP | 54.79% ± 0.90 | 38.80% ± 0.80 |
| Frozen CLIP question-only + MLP | 55.39% ± 0.11 | 45.53% ± 0.71 |
| Frozen CLIP image-only + MLP | 17.28% ± 0.29 | 27.57% ± 0.51 |
| Frozen CLIP image + question concatenation + MLP | **72.23% ± 0.86** | **50.33% ± 2.90** |

Combining image and question features achieves the highest mean among these four baselines on both datasets. This is descriptive evidence; no paired significance test was performed in this review. These new saved-checkpoint runs are not recovered notebook02/03 checkpoints. BERT is frozen, not fully fine-tuned.

## Checks and provenance

ZIP CRC/path checks passed. The eight exported code modules match the verified notebook10b asset ZIP. All reported metrics (accuracy, macro-F1, open/closed accuracy and answer coverage) were independently recomputed from all 48 saved prediction tables. All probability tensors are finite and normalised and reproduce the recorded predictions/confidences. All 36 checkpoint states load strictly into their expected baseline architectures and contain finite values.

Histories, configuration hashes, training-row membership and train-only answer vocabularies passed. All selection fits ran 30 epochs and chose the earliest best validation accuracy. SLAKE uses its official validation set. VQA-RAD uses an image-disjoint inner holdout, followed by full-training refits for the selected epoch counts. Test results do not select checkpoints. Both per-run result tables and the final summary agree. Recorded model training totals 1,731 seconds (28.9 minutes), excluding downloads/features/exports. Verification uses saved artifacts; encoder inference was not rerun locally.

The extra uploaded `10_completion_outputs.zip` is byte-identical to the previously archived transfer ZIP, not the new benchmark export. Transfer remains under `runs/10_completion/transfer_three_seeds/`; new benchmark files are preserved separately here. SHA-256 provenance is recorded in `download_provenance.json`.

## Limitations and next step

This is exploratory follow-up after earlier SLAKE test outcomes were observed. VQA-RAD's official split shares all 203 test images with training and includes 14 exact image/question/answer overlaps; report this as official held-out-question benchmark performance, not unseen-image generalisation. Three seeds do not substitute for image-grouped cross-validation. The environment emitted dependency warnings for unused packages, but the requested run completed without notebook exceptions.

Completed: these four baselines on both datasets, plus the separately verified transfer comparison. Next: the diagnostics stage, with verified transfer outputs available, for token09 test evaluation, paired transfer analysis, calibration and error/localisation figures. Cross-validation, other experimental studies and original MEVF/published PubMedCLIP reproduction remain separate outstanding work. This upload does not complete them.
