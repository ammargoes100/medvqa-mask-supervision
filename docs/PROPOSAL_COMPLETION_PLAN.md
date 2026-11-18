# Return to original proposal: active experiment work

Report work is paused at the user's request. No original proposal item is silently waived.

1. Token-level bidirectional fusion and predicted question-type routing: IMPLEMENTED AND VALIDATION RUNS VERIFIED (notebook09, 12 runs; not test/CV). Closed head is multiclass, not binary, because SLAKE closed answers are not all yes/no.
2. Restore BERT, image-only and concatenation benchmark runs with retained checkpoints. These are new runs, not recovered historical models.
3. Audit VQA-RAD release, question IDs/types and train/test conventions; then run matched SLAKE-initialised versus no-transfer heads, with and without source mask supervision. Do not silently substitute the common 1793/451 subset for the proposal's 3064/451 release.
4. Reproduce MEVF and PubMedCLIP from their official implementations; audit assets, preprocessing and answer vocabularies. Do not rename a custom CLIP classifier as either published method.
5. Implement grouped 5-fold x3 seeds on training data; keep each image's questions together, fit answer vocabularies on each fold's training portion, and use inner training-only selection (or fixed epoch budget) rather than selecting and scoring on the same fold. Test is not used for hyperparameter choice. Grouping takes priority over exact question-type stratification.
6. Study lambda {0,0.1,0.5,1}, grid {7,14}, unfrozen last encoder layers {0,2,4}, encoder initialisation. Resolve architecture/checkpoint compatibility before claiming a crossed comparison. Online encoder training cannot reuse stale frozen caches.
7. Add calibration, closed-answer confusion matrices, category analysis, IoU/correctness association and typed-question/image demo. Calibrate on validation only; distinguish posthoc test analysis from new confirmatory results.
8. Reconcile the proposal checklist only after results are executed and verified. Resume report/video afterwards.

Historical test outcomes have been observed. Subsequent SLAKE experiments are follow-up studies and will be labelled accordingly; CV cannot make the historical test untouched again.

Dependencies: Kaggle GPU execution is performed by the user. Locally tested code is not evidence that a full run has completed. Published-model assets and VQA-RAD release checks may block particular runs; report those precisely rather than omit them.

## Notebook10 implementation update

Transfer, new BERT/CLIP baselines, grouped CV on both datasets, lambda/grid studies, matched actual PubMedCLIP B/32 encoder initialisation, online2/4-layer tuning, diagnostics and demo are implemented in the staged notebook10 suite. Local tests passed; full runs are pending. No objective is marked experimentally complete on the basis of code alone. Original MEVF and published PubMedCLIP pipeline reproduction remain outstanding. See decisions/NOTEBOOK_10.md for exact scope refinements and limits.
