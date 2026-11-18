# Notebook 10b: verified VQA-RAD transfer

The uploaded ZIP and executed notebook are preserved here with SHA-256 provenance. Extraction passed ZIP CRC and path-safety checks. Only audit, features and transfer ran; all three completed. Other completion-suite stages were not run by this notebook.

## Verification

All 18 comparisons (seeds 42–44 × routing off/on × target-only/source lambda0/source lambda0.1) have both selection and final-refit checkpoints: 36 trained models total. Verified all 36 prediction tables against stored metrics, including accuracy, macro-F1, open/closed accuracy and vocabulary coverage. Probability tensors reproduce predictions/confidences and are normalised; attention tensors are finite, nonnegative, normalised and have 196 patches. Every checkpoint loads strictly into the expected architecture. All eight exported code modules match the companion assets; source-state hashes match notebook09 checkpoints.

The inner target split groups by image, has no image overlap, and selects epochs from validation only. Each final model refits all 3,064 official training questions for the selected epoch count, then scores 451 test questions. Vocabulary/supports match the corresponding training portion. Histories, configuration hashes, completion markers and summary tables agree. These are artifact checks; encoder/model inference was not rerun locally. Recorded model-training time totals 1,531 seconds (25.5 minutes), excluding downloads, feature extraction and exports.

## Test results

Mean ± sample standard deviation across three seeds; SD measures training variability on one fixed test set, not a confidence interval.

| Source training | Routing off | Routing on |
|---|---:|---:|
| VQA-RAD only | 57.43% ± 1.55 pp | 59.35% ± 3.03 pp |
| SLAKE, without mask supervision → VQA-RAD | 53.14% ± 2.22 pp | 59.94% ± 1.35 pp |
| SLAKE, with mask supervision → VQA-RAD | 54.25% ± 1.51 pp | 54.99% ± 3.66 pp |

The strongest transferred mean is only 0.59 percentage points above its routed target-only comparator. No significance claim is made. Source-mask supervision does not improve transfer in these runs. This completes the planned transfer comparison with recoverable artifacts; a negative or inconclusive outcome is still an experimental result.

## Interpretation and remaining work

The official VQA-RAD split shares all 203 test images with training and contains 14 exact image/question/answer overlaps. Report it as held-out-question benchmark performance, not unseen-image generalisation. The dataset audit found no exact RGB overlap between SLAKE source training and VQA-RAD test; that does not establish patient independence.

The pip dependency conflicts and unrelated TensorFlow CUDA message did not stop this run; the notebook reports a Tesla T4 and all requested stages completed. Do not change the working environment solely to resolve warnings for unused packages.

The original interrupted notebook10 retains partial printed evidence for other stages, but this ZIP contains no completed benchmarks, diagnostics, grid study, domain study, cross-validation or online-fine-tuning outputs. Those need their own saved-stage runs to preserve complete artifacts. Original MEVF and published PubMedCLIP MEVF/QCR reproduction are separate outstanding work; the custom domain study does not replace them.

Next stage: benchmarks, using one experiment stage at a time. Preserve this ZIP unchanged and attach it as resume data when needed; changing stages does not require rerunning transfer. Source notebooks02–09 and the interrupted notebook10 archive remain intact.
