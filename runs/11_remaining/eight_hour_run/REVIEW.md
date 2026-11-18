# Notebook11 eight-hour run: review

The job ended at its configured soft runtime budget. It did NOT finish every queued experiment. Queue status correctly records online fine-tuning as paused_at_budget; the lower-level stage status calls the same budget exception a failure, not a numerical/model failure.

## Completed and verified

- Diagnostics: 12 frozen notebook09 model evaluations on validation/test, calibration and localisation outputs, prior baseline calibration and paired transfer comparisons.
- SLAKE cross-validation: all 90 fits (6 methods × 5 image-grouped folds × 3 seeds).
- VQA-RAD cross-validation: all 90 fits with the same structure.
- Grid/mask-weight study: all 24 validation-selected fits.
- Original OpenAI/PubMedCLIP B32 encoder comparison with the custom head: all 12 validation-selected fits.

216 completed frozen-model fits and 240 prediction/probability tables checked. Model states load strictly; tensors are finite and probability/attention rows normalise. Metrics were recomputed from predictions, histories/config hashes/vocabularies checked, folds verified image-disjoint and complete, fixed-epoch CV confirmed, and fold-level signed-rank outputs reproduced. Eight exported code modules exactly match notebook11 assets. All 3,415 source files were copied and SHA-256 compared with the uploaded folder. This verifies saved artifacts; it does not rerun encoder inference or test GPU resume locally.

Additional diagnostics independently recomputed: 24 validation-fitted calibrations, all 18 paired image-cluster comparisons, and all 132 per-model target IoUs. Numerical comparisons allow floating-point tolerance across PyTorch versions.

## Cross-validation

Each seed's accuracy pools out-of-fold correct counts over all five folds. Table gives the mean and sample SD across three seeds, in percent / percentage points. These SDs describe training variability, not uncertainty over independent cohorts.

| Method | SLAKE | VQA-RAD |
|---|---:|---:|
| BERT question-only | 54.75 ± 0.85 | 36.53 ± 0.67 |
| CLIP question-only | 54.88 ± 0.38 | 36.38 ± 0.39 |
| Image-only | 19.02 ± 0.36 | 32.21 ± 0.62 |
| Image + question concatenation | 71.46 ± 0.36 | 36.74 ± 0.33 |
| Token model, lambda0 | 72.73 ± 1.46 | 34.11 ± 1.48 |
| Token model, lambda0.1 | 73.17 ± 0.64 | 34.23 ± 1.32 |

VQA-RAD token lambda labels identify SLAKE SOURCE mask supervision; no RAD masks were used. Image-disjoint CV is different from the official RAD test split with shared images, so these scores must not be substituted for or directly averaged with official test scores. The stronger seed-mean SLAKE result is not a significant mask-supervision accuracy benefit: paired fold-level signed-rank p=0.5 on SLAKE, p=1.0 on RAD. All comparisons remain exploratory with dependent training folds and multiple testing.

## Other results

Best mean validation grid setting: 14×14 with lambda0.5, 77.40% ± 1.69 points. This is validation selection, not a new test score or a reason to retune historical test results.

| Encoder / source masks | Mean validation accuracy |
|---|---:|
| OpenAI B32, lambda0 | 75.53% |
| OpenAI B32, lambda0.1 | 76.16% |
| PubMedCLIP B32, lambda0 | 77.90% |
| PubMedCLIP B32, lambda0.1 | 77.87% |

This is the real PubMedCLIP encoder with our custom architecture, not published MEVF/QCR reproduction.

Frozen notebook09 test accuracy means: routing off/lambda0 72.82%; off/lambda0.1 72.98%; on/lambda0 72.16%; on/lambda0.1 73.96%. Corresponding mean mask IoUs: 0.04276, 0.35698, 0.08063, 0.36624 on the same 11 automatic targets. These are post-test follow-up comparisons; sparse-region agreement does not prove clinical grounding.

## Online fine-tuning: partial

| Seed | Unfrozen blocks per encoder | Saved progress | Best validation accuracy so far |
|---|---:|---|---:|
| 42 | 2 | 30/30, complete | 80.72% |
| 42 | 4 | 30/30, complete | 79.49% |
| 43 | 2 | 30/30, complete | 80.25% |
| 43 | 4 | 6/30, paused | 75.02% (partial) |
| 44 | 2 | Not started | — |
| 44 | 4 | Not started | — |

The interrupted checkpoint contains model weights, encoder updates, optimizer state, shuffle-generator/CPU/CUDA RNG states, history and epoch6. The next epoch is 7. The local older PyTorch weights-only reader cannot decode float metadata; a restricted unpickler allowing only tensor/OrderedDict storage globals successfully inspected the checkpoint. No unrestricted pickle loading was used. Kaggle's actual resume has not been executed locally.

Remaining 84 epochs: 24 on seed43/layers4, then 30 each for seed44/layers2 and layers4. Completed durations were approximately 78, 93 and 78 minutes; remaining training is estimated around four hours plus data/setup/exports, not guaranteed. Preserve and restore these outputs to avoid repeating completed work. The same notebook skips queue stages marked complete and completed online fits.

Original MEVF and published PubMedCLIP pipeline reproduction remain unimplemented. Literature review, report and video remain outstanding. No full-project completion claim is made.
