# Med-VQA project — start here

**Research question:** Does supervising question-guided attention with anatomical masks improve medical visual question answering compared with the same model without mask supervision?

**Current position:** the question-only and CLIP multimodal baselines have run. A provisional 71-example training-mask subset has been reviewed and exported in Kaggle. **Notebook 05 has completed: cross-attention without mask loss reached 78.06% validation accuracy. Notebook 06 has completed: mask supervision reached 78.44% validation accuracy and improved mask alignment on nine eligible validation examples; the accuracy gain is not statistically established.**

## Project layout

```text
Computer Vision/
├── README.md                       Start here
├── docs/
│   ├── METHODOLOGY.md               Research design, stages and limitations
│   ├── RESULTS.md                   Verified results so far
│   ├── FILE_INDEX.md                Which files to open and why
│   ├── decisions/                  Mask-decoding and review decisions
│   ├── learning/                   Concept and learning guide
│   └── organization_manifest.json  File moves/copies and integrity checks
├── references/proposal/            Original submitted proposal (preserved)
├── notebooks/                      Source notebooks to import into Kaggle
│   ├── 00_foundations/             Optional introductory lesson
│   ├── 01_data_exploration/        Optional annotation-only exploration
│   ├── 02_question_baseline/       First learned baseline
│   ├── 03_multimodal_baseline/     Frozen CLIP comparison
│   ├── 04_mask_supervision/        Reviewed pilot notebook (earlier audits in history/)
│   └── 05_cross_attention/         Completed attention baseline
├── runs/                           Executed notebooks with saved outputs
│   ├── 02_question_baseline/
│   ├── 03_multimodal_baseline/
│   └── 04_mask_supervision/
│       └── history/
├── artifacts/mask_review/          Reviewed candidates and local audit tables
│   └── gallery/                    HTML gallery and supporting images
└── data/raw/slake_audit/            Original downloaded data; excluded from Git
```

## Steps and completion status

| Step | Purpose | Status |
|---|---|---|
| 00–01 | Learn foundations and inspect annotations | Optional background; not research comparisons |
| 02 | Measure question-only performance | Complete: 54.89% validation accuracy |
| 03 | Compare matched CLIP text-only and image+text classifiers | Complete: 56.22% versus 71.79% |
| 04 / 04b | Diagnose mask formats and recover RGBA labels | Historical audit iterations; retained for traceability |
| 04c | Review and export a training mask pilot | Complete: 71 provisional examples on 71 images |
| 05 | Question-guided patch attention without mask loss | Complete: 78.06% validation accuracy |
| 06 | Add mask loss and run controlled comparisons | Complete: 78.44% validation accuracy; exploratory localisation improvement |
| 07 | Final evaluation, optional transfer and report | Planned |

Read [methodology](docs/METHODOLOGY.md) for the experiment design, [results](docs/RESULTS.md) for the evidence, and [file index](docs/FILE_INDEX.md) for direct links.

## What to open now

- **Notebook 05 run:** [05 executed notebook](runs/05_cross_attention/seed42_lambda0/05_cross_attention_baseline.executed.ipynb); [verified metrics](runs/05_cross_attention/seed42_lambda0/outputs/metrics.json). **Notebook 06 source:** [06 mask-supervision comparison](notebooks/06_mask_supervision/06_mask_supervision_comparison.ipynb). Attach the companion `artifacts/notebook_06/notebook_06_assets.zip` as a Kaggle input dataset.


- To understand where we are: [methodology](docs/METHODOLOGY.md).
- To inspect the reviewed mask pilot: [04c executed notebook](runs/04_mask_supervision/04c_reviewed_mask_pilot.executed.ipynb).
- To rerun the current mask stage: [04c source notebook](notebooks/04_mask_supervision/04c_reviewed_mask_pilot.ipynb).
- To inspect review decisions: [gallery](artifacts/mask_review/gallery/review_gallery.html).

You do not need to rerun the earlier audits merely because the folders changed. Source notebook contents and executed outputs were preserved during organisation. The notebooks use Kaggle's own data/output paths, so these local folder changes do not change their Kaggle execution.

## Keep source, runs and outputs separate

1. Edit/import a notebook from `notebooks/<stage>/`.
2. Download the executed notebook with outputs and save it under `runs/<stage>/` with `.executed.ipynb` in its name. Keep a distinct run name when experimenting; do not overwrite evidence from previous comparisons.
3. Download separate checkpoints, result JSON/CSV files and configuration into `runs/<stage>/<run-name>/`. A notebook does not embed these files automatically.
4. Record dataset/model revisions, seed, configuration, checkpoint-selection rule and metrics for each experiment.
5. Update the results log after reviewing the outputs.

**Saved locally:** the downloaded [pilot alignment allowlist](runs/04_mask_supervision/reviewed_pilot/pilot_alignment_allowlist.json), verified against all 71 reviewed records. Its provenance and SHA-256 are saved alongside it. The local `artifacts/mask_review/mask_candidate_review.json` retains the full review decisions, including excluded/held examples.

**Saved locally for notebook 05:** initial/best `.pt` head checkpoints, predictions, attention maps, configuration, figures and history under `runs/05_cross_attention/seed42_lambda0/outputs/`. The large feature cache was intentionally excluded from its ZIP. Separate checkpoints from notebooks 02 and 03 are still not locally archived.

Original files in Downloads were copied, not moved. Only the Med-VQA files explicitly shared in this chat were copied; unrelated coursework remains outside this project.

Latest verified comparison: [06 executed notebook](runs/06_mask_supervision/seed42_comparison/06_mask_supervision_comparison.executed.ipynb), [outputs](runs/06_mask_supervision/seed42_comparison/outputs/), and [results interpretation](docs/RESULTS.md). Final test evaluation is complete; next: report, presentation and submission packaging.

**Final evaluation ready:** [Notebook 07](notebooks/07_final_evaluation/07_final_test_evaluation.ipynb) and [companion input ZIP](artifacts/notebook_07/notebook_07_assets.zip). See [run instructions](docs/decisions/NOTEBOOK_07.md). Kaggle evaluation completed and verified: control 74.36%, supervised 74.93% test accuracy; the gain is not statistically established. See docs/RESULTS.md.

**Latest completed run:** [07 executed notebook](runs/07_final_evaluation/seed42_frozen/07_final_test_evaluation.executed.ipynb) and [final test metrics](runs/07_final_evaluation/seed42_frozen/outputs/comparison_metrics.json).

**Exploratory follow-up ready:** [Notebook 08](notebooks/08_robustness/08_repeated_seeds_and_controls.ipynb), [input assets](artifacts/notebook_08/notebook_08_assets.zip), [protocol and instructions](docs/decisions/NOTEBOOK_08.md). Five seeds and matched controls completed and verified. Uniform-trained achieved 78.02% mean test accuracy; mask-supervision accuracy gain remains inconclusive (p=0.375). Original 02/03 checkpoints are unavailable; their test results remain missing. [Benchmark status](docs/BENCHMARK_STATUS.csv).

**Latest completed follow-up:** [08 executed notebook](runs/08_robustness/five_seeds/08_repeated_seeds_and_controls.executed.ipynb), [verified summary](runs/08_robustness/five_seeds/verified_summary.json). Experiments are complete for the reduced scope; written deliverables and video remain.

**Proposal completion resumed; report work paused.** Notebook09 token-level bidirectional fusion and soft routing completed 12 validation runs; see [verified summary](runs/09_token_routing/three_seeds/verified_summary.json) and [outstanding work](docs/PROPOSAL_COMPLETION_PLAN.md). These results do not complete transfer or cross-validation.

**Notebook10 ready for execution:** [combined suite](notebooks/10_completion_suite/10_vqarad_transfer_and_completion.ipynb), [companion assets](artifacts/notebook_10/notebook_10_assets.zip), [stage instructions and exact scope](docs/decisions/NOTEBOOK_10.md). Runs are pending. Report work remains paused.
