# File index

Paths in this document link from `docs/`. Keep filenames stable so discussions and evidence remain traceable.

| Stage | Source notebook | Executed evidence |
|---|---|---|
| Foundations | [00](../notebooks/00_foundations/00_learn_the_building_blocks.ipynb) | Optional learning material |
| Annotation exploration | [01](../notebooks/01_data_exploration/01_audit_slake_annotations.ipynb) | Optional; integrated into later notebooks |
| Question baseline | [02](../notebooks/02_question_baseline/02_slake_first_experiment.ipynb) | [02 executed](../runs/02_question_baseline/02_slake_first_experiment.executed.ipynb) |
| CLIP baseline | [03](../notebooks/03_multimodal_baseline/03_clip_multimodal_baseline.ipynb) | [03 executed](../runs/03_multimodal_baseline/03_clip_multimodal_baseline.executed.ipynb) |
| Cross-attention baseline | [05](../notebooks/05_cross_attention/05_cross_attention_baseline.ipynb) | [05 executed](../runs/05_cross_attention/seed42_lambda0/05_cross_attention_baseline.executed.ipynb) |
| Mask-supervision comparison | [06](../notebooks/06_mask_supervision/06_mask_supervision_comparison.ipynb) | [06 executed](../runs/06_mask_supervision/seed42_comparison/06_mask_supervision_comparison.executed.ipynb) |
| Current reviewed masks | [04c](../notebooks/04_mask_supervision/04c_reviewed_mask_pilot.ipynb) | [04c executed](../runs/04_mask_supervision/04c_reviewed_mask_pilot.executed.ipynb) |
| Original mask audit | [04 history](../notebooks/04_mask_supervision/history/04_mask_grounding_audit.ipynb) | [04 executed history](../runs/04_mask_supervision/history/04_mask_grounding_audit.executed.ipynb) |
| Repaired mask audit | [04b history](../notebooks/04_mask_supervision/history/04b_mask_grounding_audit_repaired.ipynb) | [04b executed history](../runs/04_mask_supervision/history/04b_mask_grounding_audit_repaired.executed.ipynb) |

## Review and provenance

- [Original proposal](../references/proposal/MedVQA_Project_Proposal.pdf): preserved source document; methodology explains deviations.
- [Learning guide](learning/PROJECT_GUIDE.md): terminology and learning progression.
- [Mask repair decisions](decisions/MASK_REPAIR.md).
- [Question/mask review decisions](decisions/MASK_CANDIDATE_REVIEW.md).
- [Machine-readable review manifest](../artifacts/mask_review/mask_candidate_review.json): exact identities and decisions.
- [Mask recovery summary](../artifacts/mask_review/mask_repair_results.json) and [inventory](../artifacts/mask_review/mask_repair_inventory.csv).
- [Review gallery](../artifacts/mask_review/gallery/review_gallery.html): all 76 original candidate pairs. Keep its `images/` subfolder alongside the HTML.
- [Organisation manifest](organization_manifest.json): where files were moved/copied; copies include SHA-256 hashes.

## Files still in Kaggle

The executed notebooks record creation of checkpoints, histories, prediction tables, configuration and the final pilot allowlist. The downloaded pilot allowlist is now archived and verified: [pilot_alignment_allowlist.json](../runs/04_mask_supervision/reviewed_pilot/pilot_alignment_allowlist.json). Notebook 05 and 06 ZIPs, checkpoints and extracted outputs are also archived under their versioned runs directories.

Download them into the matching `runs/<stage>/<run-name>/` folder when available. In particular preserve:

- Notebook 02: `best_model.pt`, `vocabularies.json`, prediction/history CSV and metrics/config JSON.
- Notebook 03: both classifier `.pt` files, answer vocabulary, results/config, histories and validation predictions; feature files are reproducible caches.
- Notebook 04c: the pilot allowlist is saved; other reviewed candidate JSON/CSV and Kaggle audit summaries can also be archived.

Do not rename the local decision manifest as though it were the Kaggle-exported allowlist; they have different roles and provenance.

## Notebook 05 outputs now archived

- [Original output ZIP](../runs/05_cross_attention/seed42_lambda0/05_cross_attention_lambda0_outputs.zip).
- [Metrics](../runs/05_cross_attention/seed42_lambda0/outputs/metrics.json), [configuration](../runs/05_cross_attention/seed42_lambda0/outputs/config.json), [predictions](../runs/05_cross_attention/seed42_lambda0/outputs/validation_predictions.csv).
- [Initial head](../runs/05_cross_attention/seed42_lambda0/outputs/initial_head.pt) and [best head](../runs/05_cross_attention/seed42_lambda0/outputs/best_head.pt).
- [Learning curves](../runs/05_cross_attention/seed42_lambda0/outputs/learning_curves.png).
- [Download verification](../runs/05_cross_attention/seed42_lambda0/download_provenance.json).

## Final evaluation

- [07 source notebook](../notebooks/07_final_evaluation/07_final_test_evaluation.ipynb) — completed; [executed notebook](../runs/07_final_evaluation/seed42_frozen/07_final_test_evaluation.executed.ipynb) and [outputs](../runs/07_final_evaluation/seed42_frozen/outputs/).
- [07 companion assets](../artifacts/notebook_07/notebook_07_assets.zip) — frozen notebook06 heads and configuration.
- [Frozen protocol](decisions/NOTEBOOK_07_PROTOCOL.json) and [instructions](decisions/NOTEBOOK_07.md).

## Exploratory robustness follow-up

- [08 notebook](../notebooks/08_robustness/08_repeated_seeds_and_controls.ipynb) and [assets ZIP](../artifacts/notebook_08/notebook_08_assets.zip): Kaggle execution completed; [08 executed](../runs/08_robustness/five_seeds/08_repeated_seeds_and_controls.executed.ipynb), [outputs](../runs/08_robustness/five_seeds/outputs/).
- [08 protocol](decisions/NOTEBOOK_08_PROTOCOL.json) and [instructions](decisions/NOTEBOOK_08.md).
- [Exact test chance IoU](../artifacts/notebook_08/test_chance_iou.json).
- [Benchmark status](BENCHMARK_STATUS.csv): distinguishes validation/test and missing results.

## Token-level fusion and routing

- [09 source](../notebooks/09_token_routing/09_token_bidirectional_routing.ipynb).
- [09 executed](../runs/09_token_routing/three_seeds/09_token_bidirectional_routing.executed.ipynb), [verified summary](../runs/09_token_routing/three_seeds/verified_summary.json), and extracted outputs in the same run folder. Validation only.

## Transfer and completion suite

- [10 notebook](../notebooks/10_completion_suite/10_vqarad_transfer_and_completion.ipynb); [10 assets](../artifacts/notebook_10/notebook_10_assets.zip).
- [Stage instructions](decisions/NOTEBOOK_10.md); code in src/medvqa/extended/. Transfer verified; other stages require complete saved outputs (see the 10b entry below).
- Audited official RAD annotation copies in references/dataset_audits/.

## Notebook 10b: completed transfer recovery

- [Executed notebook](../runs/10_completion/transfer_three_seeds/10b_single_stage_recovery.executed.ipynb).
- [Original output ZIP](../runs/10_completion/transfer_three_seeds/10_completion_outputs.zip) and [extracted outputs](../runs/10_completion/transfer_three_seeds/outputs/).
- [Review and results](../runs/10_completion/transfer_three_seeds/REVIEW.md), [verification](../runs/10_completion/transfer_three_seeds/verification.json), and [download provenance](../runs/10_completion/transfer_three_seeds/download_provenance.json).

## Notebook 10c: benchmark run prepared

- [10c benchmarks notebook](../notebooks/10_completion_suite/10c_benchmarks.ipynb): audit/features/benchmarks only, 24 evaluations across two datasets and three seeds; uses existing notebook10b assets. GPU execution completed and verified (see archived benchmark results below).
- Download `10c_benchmark_outputs.zip` after the final export; transfer is not rerun.

## Notebook 10c: verified benchmark outputs

- [Executed notebook](../runs/10_completion/benchmarks_three_seeds/10c_benchmarks.executed.ipynb), [original ZIP](../runs/10_completion/benchmarks_three_seeds/10c_benchmark_outputs.zip) and [extracted outputs](../runs/10_completion/benchmarks_three_seeds/outputs/).
- [Review](../runs/10_completion/benchmarks_three_seeds/REVIEW.md), [verification](../runs/10_completion/benchmarks_three_seeds/verification.json) and [download provenance](../runs/10_completion/benchmarks_three_seeds/download_provenance.json).

## Notebook 10d: diagnostics prepared

- [Diagnostics notebook](../notebooks/10_completion_suite/10d_diagnostics.ipynb), uses existing notebook10b assets plus [verified diagnostic inputs](../artifacts/notebook_10d/notebook_10d_diagnostic_inputs.zip).
- No model training; notebook09 fixed-model evaluation and 10b/10c saved-result analysis. Download `10d_diagnostics_outputs.zip` after final export. Kaggle execution pending.

## Consolidated remaining queue (11)

- [Single notebook](../notebooks/11_remaining_suite/11_remaining_experiments.ipynb) and [single asset ZIP](../artifacts/notebook_11/notebook_11_assets.zip). Supersedes separate 10d and other pending stage notebooks for convenience.
- Runs diagnostics, grid/domain studies, both 5-fold × 3-seed CV suites and six online runs. Retains original budgets. Includes verified prior diagnostic inputs, not prior training reruns.
- Runtime budget and per-stage status; complete fits reusable, online epoch checkpoints include optimiser/RNG state. Kaggle execution and real GPU resume remain unverified. Output: `11_remaining_outputs.zip`.
- Original MEVF / published PubMedCLIP pipeline reproductions remain unimplemented and are explicitly missing in its final checklist; report/video not generated.

## Notebook11: eight-hour outputs archived

- [Executed notebook](../runs/11_remaining/eight_hour_run/11_remaining_experiments.executed.ipynb), [outputs](../runs/11_remaining/eight_hour_run/outputs/), [review](../runs/11_remaining/eight_hour_run/REVIEW.md), [verification](../runs/11_remaining/eight_hour_run/verification.json), and [provenance](../runs/11_remaining/eight_hour_run/download_provenance.json).
- Diagnostics, CV, grid and domain complete; online paused with three completed models and one epoch6 resume checkpoint.

## Resume notebook11 online tuning

- [Automatic-resume notebook](../notebooks/11_remaining_suite/11_resume_remaining_experiments.ipynb), with existing notebook11 assets and [repacked progress ZIP](../artifacts/notebook_11/11_resume_outputs.zip).
- Restores ZIP or extracted folder; resumes epoch7 of seed43/layers4 and skips completed work. Skips frozen feature extraction when only online remains. Restore/conflict tests passed; GPU continuation still requires Kaggle execution.
