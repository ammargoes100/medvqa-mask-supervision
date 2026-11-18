# Notebook 08: post-test robustness follow-up

Status: full Kaggle run completed and verified. All 20 training runs and 28 evaluations archived under runs/08_robustness/five_seeds/. Mean test accuracy: uniform-trained 78.02%, supervised 75.93%, unsupervised 75.51%; mask-supervision signed-rank p=0.375. See RESULTS.md for alignment and intervention findings and post-test limitations.

## Run instructions

Import notebooks/08_robustness/08_repeated_seeds_and_controls.ipynb (about 80 KB). Attach artifacts/notebook_08/notebook_08_assets.zip (about 5.5 MB) as a Kaggle input dataset; it is not the notebook import file. Enable T4 GPU and Internet, then Run All. Download 08_robustness_outputs.zip and the executed notebook. Twenty training runs are scheduled; historical 71-second timing suggests about 24 minutes for head training, but runtime is not guaranteed.

## Scope and controls

Five predeclared seeds [42,43,44,45,46], four methods, 30 epochs each, same full-frame CLIP features, official train/validation/test splits and answer vocabulary. Each seed pairs lambda=0, lambda=0.1 and uniform-trained heads from identical initial parameters. The unused query/key layers are frozen for uniform training; remaining classifier/value/question pathway matches. Image-only averages contextual patch values and excludes question input, with fewer parameters. Parameter counts are exported.

Checkpoint selection is earliest maximum validation answer accuracy. Test inference starts only after all training runs have selected their checkpoints. All seeds are reported. Repeated-seed tables include mean/sample SD, paired count differences and an exhaustive signed-rank sign-permutation test with tied average ranks and zero differences removed. With five nonzero pairs the minimum two-sided p-value is 0.0625; do not change the hypothesis direction or add seeds in response to the p-value. This estimates training variability conditional on one dataset, not independent patient uncertainty or 5-fold cross-validation.

The inference intervention replaces attention weights of the supervised model with uniform weights while keeping learned values/classifier fixed. It is run on each repeated-seed model and on the original frozen notebook06/07 checkpoint. Baseline reproduction mismatches against archived predictions are saved and must be reviewed. A prediction change measures sensitivity to this intervention, not anatomical faithfulness; contextual CLIP tokens contain globally mixed information. The uniform-trained control and inference-only replacement answer different questions.

## Timing of analysis

This protocol was designed after notebook07 test results were inspected. Label all new comparisons exploratory post-test follow-up, preserving notebook07 as the original frozen evaluation. Do not call these new experiments independently pre-registered or a new untouched test. Do not tune on test performance.

## Chance IoU and KL

The exact expected IoU of a uniformly selected set of 40 distinct patches from 196 is calculated using the hypergeometric distribution of overlap with each mask. Average X/(40+mask_size−X), not the ratio of expected intersection to expected union. For the 11 archived test regions the mean is 0.0727745054603834. Main table: chance 0.0728, answer-only 0.0825, mask-supervised 0.3707. This chance comparison is descriptive, not a localisation significance test. Deterministic top40 from uniform attention is arbitrary because all weights tie, so it is not the chance baseline.

Per user preference, KL is omitted from the main result summary and retained only in training diagnostics and archived original outputs. The KL loss remains part of the method and must still be explained.

## Missing original baselines

User confirmed only notebooks remain for 02 and 03; original best_model.pt/vocabularies.json and CLIP head checkpoints are unavailable. Their verified validation numbers remain in the benchmark table, with test values explicitly missing. Retraining would be a new experiment, not scoring the original checkpoint; it is not silently substituted here. VQA-RAD transfer, MEVF, PubMedCLIP, routing and five-fold CV remain unimplemented.

Statistical reference: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html (ties/zeros require appropriate permutation handling). The notebook uses its own tested exhaustive enumeration for five pairs, with no SciPy runtime dependency.
