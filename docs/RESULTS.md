# Verified results so far

The first table contains single-seed validation results selected on validation performance. Final held-out test results are reported separately in the Notebook 07 section below. All results come from archived executed notebooks.

| Method | Accuracy | Open accuracy | Closed accuracy | Macro-F1 |
|---|---:|---:|---:|---:|
| Majority training answer | 17.28% | 0.00% | 43.13% | 0.0024 |
| Mean-word-embedding question-only | 54.89% | 51.98% | 59.24% | 0.3213 |
| Frozen CLIP question-only control | 56.22% | 50.55% | 64.69% | 0.3029 |
| Frozen CLIP image+question concatenation | 71.79% | 74.64% | 67.54% | 0.4484 |
| Frozen CLIP patch cross-attention, lambda=0 | 78.06% | 76.39% | 80.57% | 0.4658 |
| Same cross-attention + mask loss, lambda=0.1 | 78.44% | 78.29% | 78.67% | 0.5042 |

The matched CLIP comparison improves by 15.57 percentage points, a net 164 additional correct answers among 1,053 validation records. Wrong-image assignments yield mean accuracy 41.84%, with population SD 1.40 percentage points across five assignments. That SD is not a confidence interval or training-seed uncertainty.

## Mask audit progression

| Stage | Finding |
|---|---|
| 04 initial loader | 162 accepted masks; 20 candidate questions |
| 04b RGBA repair | 328 decoded masks: 284 nonempty, 44 empty; 122 excluded; 76 candidate questions |
| 04c direct-question filtering | 75 automatic candidates |
| 04c reviewed export | 71 provisional pilot examples; four held; one original relational candidate excluded |

The earlier raw audit summary in 04c reports zero approvals; the final reviewed export supersedes that intermediate summary. All 71 exported examples passed identity and target-generation checks in Kaggle. These checks establish technical usability, not perfect anatomical annotations.

Notebook 06 mask-supervision results are verified below.

## Notebook 05 verified run

Archived at `runs/05_cross_attention/seed42_lambda0/`. The downloaded notebook, original ZIP and extracted files are preserved. Predictions independently reproduce overall/open/closed accuracy and macro-F1; 822/1,053 answers are correct. Best checkpoint is epoch 24, matching the history. Initial and best head checkpoints and 1,053×196 attention weights are included.

Feature extraction took 17.96 seconds and head training 71.34 seconds in this run. The head has 485,980 trainable parameters. PyTorch reports peak head allocated GPU memory of 113,418,752 bytes; this is not total GPU usage.

Training accuracy reaches about 95.2% while validation fluctuates around 75–78%, indicating increasing overfitting. Epoch 24 is retained rather than epoch 30. This model's validation score is 6.27 percentage points above notebook 03, but preprocessing and architecture differ; it is not an architecture-only causal comparison.

The four fixed validation examples have concentrated attention, sometimes on background/border patches. These observations are not quantitative localisation results. Frozen contextual patch tokens already mix information across the image. No mask loss was used.

Installation reports dependency conflicts with preinstalled Gradio/Diffusers (which the notebook does not use) and Pillow. The executed training nevertheless completes. A separate CUDA-related library warning does not imply CPU training: PyTorch identifies cuda:0/Tesla T4 and reports GPU allocation. Record the software environment; do not represent it as conflict-free.

The matched comparison has now completed in notebook 06.

## Notebook 06 verified comparison

Archived at `runs/06_mask_supervision/seed42_comparison/`, preserving the executed notebook, original ZIP, extracted outputs and SHA-256 provenance. Both arms completed 30 epochs, exposing all 71 eligible training examples each epoch. The control exactly reproduces notebook 05 predictions and checkpoint tensors. Initial checkpoint and allowlist identities match their archived originals. Prediction-derived accuracy/F1, checkpoint selection and all 18 localisation rows were independently checked; attention tensors are finite, nonnegative and normalised.

Control: 822/1,053 correct, best epoch 24. Mask-supervised: 826/1,053 correct, best epoch 27. Supervision fixes 80 previous errors but introduces 76 errors, giving a net four correct answers (+0.38 percentage points). Open accuracy increases by 1.90 points; closed accuracy decreases by 1.90 points. The paired image-cluster 95% bootstrap interval for overall accuracy difference is −1.71 to +2.37 points; two-sided randomisation p=0.786 (96 images). This does not establish a reliable answer-accuracy benefit or equivalence. These are exploratory, validation-selected, single-seed results.

On nine automatically eligible validation questions (seven liver, one kidney, one spleen), mean top-40-patch mask IoU rises from 0.0741 to 0.2573 (higher is better). IoU improves on eight examples and ties on one. This supports improved alignment on this small subset, not general anatomical grounding or clinical validity. Targets have not received expert review; the 71-example training subset is liver-heavy. Frozen contextual patches mix global information, so attention is not proof of causal reasoning.

The three fixed attention figures show less isolated border attention and more overlap with target regions after supervision, with residual off-target attention. Head training takes 71.11 seconds (control) and 71.69 seconds (supervised), excluding 16.17 seconds shared feature extraction. Dependency warnings remain in the completed notebook and should be disclosed for reproducibility.

The frozen-model final test evaluation is now complete (below). Report this validation comparison without claiming a significant accuracy improvement. Report and presentation remain outstanding.

## Notebook 07: verified final held-out test evaluation

The unchanged notebook and frozen protocol completed on Tesla T4. Archived at `runs/07_final_evaluation/seed42_frozen/`, including original ZIP, executed notebook, extracted outputs and file hashes. Exact checkpoint/configuration/vocabulary hashes match the pre-test protocol; no retraining or test-based checkpoint selection occurred. All 17 code cells executed without an exception. Installer dependency conflicts with unused Gradio/Diffusers remain recorded; PyTorch GPU inference completed.

| Frozen model | Correct / total | Test accuracy | Open accuracy | Closed accuracy | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Cross-attention, lambda=0 | 789 / 1,061 | 74.36% | 72.87% | 76.68% | 0.4109 |
| Cross-attention + mask loss, lambda=0.1 | 795 / 1,061 | 74.93% | 74.11% | 76.20% | 0.4306 |

Supervision corrects 85 control errors but introduces 79 errors, a net six correct answers (+0.57 percentage points). Paired image-cluster 95% bootstrap interval: −1.72 to +2.82 percentage points; two-sided randomisation p=0.691. The accuracy gain is not statistically established; this is not evidence of equivalence. Interval and p-value were independently reproduced from predictions (5,000 bootstrap and 10,000 sign-flip replicates over 96 images). They describe sampling uncertainty conditional on the two models, not training-seed variation.

All 1,061 English questions are scored. Two answers fall outside the fixed training vocabulary and count as incorrect. The 96 test image paths do not overlap training or validation paths; this does not establish patient independence or absence of duplicate image content.

Secondary localisation uses 11 automatically eligible test questions: eight liver, two kidney, one stomach. Mean top-40-patch IoU increases from 0.0825 to 0.3707. These figures describe a small, liver-dominated, non-expert-verified subset; they do not demonstrate general clinical grounding or faithful causal reasoning. Attention distributions and all 22 per-model localisation rows were independently verified from the saved tensors.

Main conclusion: sparse anatomical mask supervision improved measured attention alignment on the eligible held-out subset, while a reliable answer-accuracy improvement was not demonstrated. Earlier baseline comparisons remain validation results and must not be presented as test benchmarks. Both models score below their validation-selected accuracies; the test scores are the final held-out estimates for this experiment.

Feature extraction took 9.03 seconds. Recorded head inference times were 0.613 seconds (control) and 0.327 seconds (supervised); these single ordered timings are not a controlled speed comparison. Final evaluation is complete. Remaining submission work: report, literature/distribution/error analysis, presentation/video, reproducibility packaging and submission verification. Do not retune on these test results.

## Chance-IoU reference and follow-up status

Exact random-top40 expected IoU across the same 11 test regions is **0.07277**. This uses a uniform random 40-element subset of the 196 patches and the actual size of each target. The expectation of the IoU ratio is calculated exactly under the hypergeometric distribution and then averaged across regions.

| Localisation method on 11 test regions | Mean patch IoU |
|---|---:|
| Random 40 patches: exact expectation | 0.0728 |
| Original answer-only attention | 0.0825 |
| Original mask-supervised attention | 0.3707 |

This is a descriptive chance comparison, not a significance test or evidence of general clinical grounding. KL is retained in archived diagnostics, not used as the main reported localisation measure. Details and per-target values: artifacts/notebook_08/test_chance_iou.json and test_chance_iou.csv.

Notebook08 completed five seeds per method, image-only and uniform-trained controls, and uniform-attention inference interventions. Verified results follow. It was designed after test results were observed and must be reported as an exploratory follow-up. Five seeds do not replace 5-fold CV or independently sampled clinical test datasets. Original notebook02/03 weights are unavailable (confirmed by user); their test scores cannot be recovered from executed notebooks alone. No replacement test numbers are reported.

## Notebook 08: verified exploratory robustness results

All 20 training runs (four methods × five seeds 42–46) completed 30 epochs; total recorded training time was 1,332 seconds (22.2 minutes), excluding setup/features. All 22 code cells executed without exceptions. Archived at `runs/08_robustness/five_seeds/`. Source/protocol/asset hashes match, matched methods share identical initial tensors per seed, all checkpoints follow earliest maximum validation accuracy, and all eligible exposure counts are 71 per epoch. Seed42 reproduces original validation predictions; original frozen test heads reproduce notebook07 predictions exactly.

All 28 test prediction tables, normalised attention tensors, 132 localisation rows and the signed-rank result were independently checked. Main test results below are means ± sample SD across five training seeds on the same 1,061 questions. SD is not a confidence interval or patient-level uncertainty.

| Method | Test accuracy, mean ± SD | Macro-F1, mean |
|---|---:|---:|
| Image-only mean contextual patches | 18.59% ± 0.63 pp | 0.0092 |
| Learned attention, lambda=0 | 75.51% ± 1.35 pp | 0.4241 |
| Learned attention + masks, lambda=0.1 | 75.93% ± 0.88 pp | 0.4294 |
| Uniform attention trained from the start | **78.02% ± 0.62 pp** | **0.4518** |
| Supervised model, uniform weights substituted at inference | 71.10% ± 1.65 pp | 0.3590 |

Mask supervision changes correct-answer counts by [+6,+7,+5,−7,+11] across seeds, a mean +0.415 percentage points (SD 0.638 points). Exact paired signed-rank statistic 3.5, two-sided p=0.375. A reliable accuracy gain is not established. These seeds quantify training variability on one dataset; they do not implement cross-validation or independent dataset replication.

Uniform attention trained from the start has the highest mean accuracy of the tested follow-up heads, 2.09 percentage points above supervised learned attention and 2.51 above unsupervised learned attention. This supports the simpler pooling control in this setup and does not support a claim that learned question-guided weighting improves answer accuracy. It is a descriptive comparison, not a new confirmatory superiority test. Full-frame features and training/selection budget match; query/key parameters are unused/frozen in the uniform control, and image-only has fewer parameters. Image-only's low score is consistent with the difficulty of choosing an answer without knowing the question; it does not establish that images are useless when paired with questions.

Replacing already-trained supervised attention with uniform weights reduces average accuracy by 4.83 percentage points (75.93% to 71.10%); every seed declines. On the original frozen seed42 checkpoint, accuracy falls from 74.93% to 72.29% (−2.64 points). This establishes sensitivity to this particular intervention, not faithful anatomical reasoning. It does not contradict the stronger uniform-trained model: training can adapt the value/classifier pathways to uniform pooling, whereas an inference-only replacement changes the learned computation without adaptation.

| Localisation on the same 11 test regions | Mean IoU ± seed SD |
|---|---:|
| Uniform random 40-patch reference, exact expectation | 0.07277 (fixed reference) |
| Learned attention, lambda=0 | 0.07080 ± 0.04788 |
| Learned attention + masks, lambda=0.1 | 0.36924 ± 0.00905 |

Supervision improves mean IoU in every seed and shows consistent alignment on this small subset (eight liver, two kidney, one stomach questions). Do not treat 5×11 measurements as 55 independent test regions. Masks are automatically associated, not expert-verified. Uniform attention has tied weights; deterministic top40 from those ties is not a meaningful chance estimator. KL stays in training diagnostics, not the main localisation result.

**Updated research conclusion:** sparse anatomical supervision reliably improves the observed alignment measure across these five seeds, but a reliable answer-accuracy improvement is not demonstrated. Uniform pooling trained from the start achieves the strongest mean answer accuracy among these follow-up heads. Attention replacement shows model sensitivity, not causal anatomical faithfulness.

All notebook08 comparisons were designed after notebook07 test outcomes were known and must be labelled exploratory post-test follow-up. Notebook07 remains the original frozen evaluation. Original 02/03 checkpoints are unavailable; their test scores remain missing. VQA-RAD transfer, MEVF, PubMedCLIP, routing and 5-fold CV remain unimplemented. Next: assemble the report, literature review, presentation/video and reproducible submission package; do not tune against these test outcomes.

## Notebook 09: token-level fusion and routing (validation only)

Completed and verified: 12 runs, three seeds (42–44), routing off/on crossed with lambda0/lambda0.1. The uploaded executed notebook retains the original duplicate routing-key bug but runs the corrective cell before training. The saved runtime protocol correctly contains [False, True]. Its ZIP was also present in Downloads and is archived with the notebook at runs/09_token_routing/three_seeds/. All answer/type/category metrics were recomputed from 12 prediction tables; 30-epoch histories, earliest best checkpoints, 71 eligible exposures per epoch, matched initial states and normalised attention tensors passed checks.

| Routing | Mask weight | Validation accuracy mean ± seed SD |
|---|---:|---:|
| Off | 0 | 76.86% ± 0.81 pp |
| Off | 0.1 | 76.89% ± 0.70 pp |
| On | 0 | 75.63% ± 2.96 pp |
| On | 0.1 | 77.27% ± 2.05 pp |

These are validation-selected scores, not test estimates. With masks, routing increases the mean by 0.38 points relative to no routing; without masks, routing decreases the mean by 1.23 points. Mask supervision increases the routed mean by 1.65 points but the non-routed mean by only 0.03 points. Variability is substantial and only three seeds are available; do not claim reliable superiority or interaction from these descriptive averages. Routed unsupervised seed44 reaches only 72.36%, contributing to its high variability.

Predicted question-type accuracy averages 99.97% without routing, 94.59% with routing/no masks, and 95.85% with routing/masks. Category accuracy is about 99.8–99.9%. These auxiliary accuracies concern linguistic type/category recognition, not clinical answer quality or proof of image grounding. Routing's shared optimisation can change its type predictor; the exact cause of the observed decline has not been isolated.

The token-level bidirectional architecture, soft predicted open/closed multiclass routing and auxiliary objectives have now been executed. It is not a pure architecture-only comparison with earlier pooled-query experiments because token representation and auxiliary objectives also differ. Frozen encoders remain; transfer, CV, domain checkpoints, wider grids, diagnostics and demo remain on the proposal completion plan. Report work remains paused.

## Notebook10 interrupted-session evidence

The supplied notebook output shows transfer, benchmark, grid, domain and both grouped-CV stages finished before interruption during online two-layer tuning, seed42 epoch7. The original ZIP/checkpoints/predictions were not supplied and have not been recovered. Rendered tables and console logs are preserved at runs/10_completion/interrupted_session/. Transfer18 and domain12 tables are complete; benchmark20/24 and each CV20/90 are partial displays. Grid shows8 aggregate means. These are notebook-reported results, not independently verified experiment artifacts; do not claim complete numerical CV recovery. See RECOVERY_NOTES.md before rerunning.


## Notebook 10b: verified VQA-RAD transfer

Mean ± sample standard deviation across three seeds; SD measures training variability on one fixed test set, not a confidence interval.

| Source training | Routing off | Routing on |
|---|---:|---:|
| VQA-RAD only | 57.43% ± 1.55 pp | 59.35% ± 3.03 pp |
| SLAKE, without mask supervision → VQA-RAD | 53.14% ± 2.22 pp | 59.94% ± 1.35 pp |
| SLAKE, with mask supervision → VQA-RAD | 54.25% ± 1.51 pp | 54.99% ± 3.66 pp |

The strongest transferred mean is only 0.59 percentage points above its routed target-only comparator. No significance claim is made. Source-mask supervision does not improve transfer in these runs. This completes the planned transfer comparison with recoverable artifacts; a negative or inconclusive outcome is still an experimental result.


All 18 comparisons and 36 selection/refit models passed saved-artifact checks. See `runs/10_completion/transfer_three_seeds/REVIEW.md` and `verification.json`. Only audit/features/transfer are complete in this upload. Official RAD test images overlap training; these scores do not measure unseen-image generalisation. Earlier status statements above describe their respective notebook milestones and are superseded here for VQA-RAD transfer.


## Notebook 10c: verified benchmarks

Accuracy mean ± sample SD across three training seeds. SD is in percentage points; it is not a confidence interval.

| Method | SLAKE | VQA-RAD |
|---|---:|---:|
| Frozen BERT question-only + MLP | 54.79% ± 0.90 | 38.80% ± 0.80 |
| Frozen CLIP question-only + MLP | 55.39% ± 0.11 | 45.53% ± 0.71 |
| Frozen CLIP image-only + MLP | 17.28% ± 0.29 | 27.57% ± 0.51 |
| Frozen CLIP image + question concatenation + MLP | **72.23% ± 0.86** | **50.33% ± 2.90** |

Combining image and question features achieves the highest mean among these four baselines on both datasets. This is descriptive evidence; no paired significance test was performed in this review. These new saved-checkpoint runs are not recovered notebook02/03 checkpoints. BERT is frozen, not fully fine-tuned.


All 24 evaluations, 36 checkpoints and 48 prediction/probability tables passed saved-artifact verification. See `runs/10_completion/benchmarks_three_seeds/REVIEW.md` and `verification.json`. Official VQA-RAD shares images between training and test. These new baselines supersede earlier missing-baseline status statements for these specific methods; original notebook02/03 checkpoints remain unavailable.


## Notebook11: verified eight-hour run

Diagnostics, 180 grouped-CV fits, 24 grid fits and 12 domain fits completed. Online fine-tuning stopped at the soft budget: 3/6 models complete, fourth at epoch6. Full results and verification scope: `runs/11_remaining/eight_hour_run/REVIEW.md`.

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

