# Notebook10: transfer and completion suite

Status: implemented, local synthetic tests and archive checks passed; full Kaggle stages NOT executed. Do not mark CV, transfer, fine-tuning or domain comparison complete until downloaded outputs are verified.

## Files and execution

- Notebook: notebooks/10_completion_suite/10_vqarad_transfer_and_completion.ipynb (about 15 KB).
- Companion input dataset: artifacts/notebook_10/notebook_10_assets.zip (about 35 MB).
- T4 GPU and Internet. Import only the .ipynb as a notebook; upload the ZIP as an input dataset.
- All implemented stages are enabled. They are substantial and can exceed one session together. CV alone schedules 180 fits; transfer selects then refits 18 arms, plus baseline/grid/domain/online runs. Previous 71-second head timing is not a promise for token models or online fine-tuning.
- Edit STAGES to run in portions. Per-model complete.json permits reuse after a completed fit. Partial fits restart. Stage errors are recorded and outputs exported in a finally block. Export also has a separate cell runnable anytime.
- Preserve 10_completion_outputs.zip and executed notebook. For another session attach the original assets and the output ZIP, set RESUME_ZIP to its Kaggle path, then rerun settings/import cells and remaining stages. Frozen feature caches regenerate; code/config and source-checkpoint hashes protect completed-model reuse.

## Dataset audit actually performed locally

Used official MEVF archive linked by https://github.com/aioz-ai/MICCAI19-MedVQA at Git revision 3a98d13811275d8fc9cbb4bfdf0d362e0231b653.
Archive: https://huggingface.co/datasets/aiozai/MEVF/resolve/7b3bd1b1ef8965eb35ff61a1f6fada25377765ea/data_RAD.zip (422,137,871 compressed bytes).
Read its JSON annotations through HTTP byte ranges without executing archive contents:
- trainset.json: 3,064 questions, 314 unique image filenames. 1,821 CLOSED, two 'CLOSED ' and 1,241 OPEN before whitespace normalisation.
- testset.json: 451 questions, 203 images, 272 CLOSED / 179 OPEN.
- All 203 test image filenames occur in training. Question IDs are disjoint. This is the official question-level benchmark, not unseen-image testing.
- SHA256 train: 3b0567673ae224b6489ca1bc4ce05cda642223d5cf4f17db8fbf7010c872e00f.
- SHA256 test: 3d32a047592cb680e18054030b38b1a44d6b17105fc62d3088c8655d56a00ced.
- Runtime additionally audits exact RGB duplicate identities across SLAKE source training and RAD test and stops if overlap is found. Patient independence is not established by hashes.
- Rejected mirror abhay2812/vqa-rad: audited card currently lists 1794/450, not this proposal's split. No silent substitution.

## Implemented stages

Transfer: seeds42–44; routing off/on; target-only, source-lambda0, source-lambda0.1. Source heads are matched notebook09 seeds. Target answer output layers, supports and category head reset; compatible representation layers/type predictor transfer. An image-grouped inner split selects epoch count. Full official training set is refit for that budget before test scoring. All answers/vocabularies come from the corresponding training portion. No RAD mask loss.

Benchmarks: frozen BERT-base CLS + MLP, CLIP question-only, projected image-only and global concatenation on both datasets. All new runs retain weights; they do not recover lost notebook02/03 checkpoints. Full-frame preprocessing is shared. BERT is frozen, not a fully fine-tuned BERT baseline.

CV: six methods x5 image-grouped approximately type-stratified folds x3 seeds on each official training set. Outer held-out folds do not choose epochs: fixed30. Fold-specific vocabulary/supports. RAD token arms transfer corresponding SLAKE source-lambda checkpoints; lambda refers to source masks, not unavailable RAD masks. Wilcoxon uses five fold-level paired differences after aggregating seeds; it does not treat 15 correlated scores as independent. Overlapping training folds and multiple comparisons limit interpretation.

Grid: lambda0/.1/.5/1 x 7/14 grids x3 seeds. The 7-grid comes from pooling ViT-B/16 contextual patches, not changing the pretrained patch size. Validation only. This is a joint lambda/grid study, not an exhaustive joint cross with every encoder/fine-tuning choice.

Domain initialisation: verified official PubMedCLIP checkpoint family is ViT32, RN50, RN50x4, not B16. Stage compares original OpenAI B/32 revision 3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268 with actual PubMedCLIP B/32 revision c5885a5c0ba8ac8d86341e57c8466e49783874c1. Lambda0/.1 x3 seeds, same custom token head. Official training code confirms a checkpoint dictionary with state_dict and optimiser metadata; strict conversion transposes projections and splits fused Q/K/V parameters. Shape/extra-key checks fail closed, and weights_only loading is required. Real checkpoint conversion has not been executed locally. This is NOT a reproduction of the published PubMedCLIP MEVF/QCR pipeline.

Online fine-tuning: last2/4 transformer blocks in BOTH CLIP encoders, lambda.1/grid14/routing on, three seeds. Raw images/text pass through encoders each batch; cached frozen features are not used. Effective batch32 via microbatch4 accumulation, encoder LR1e-5/head LR1e-3. Alignment reduction uses the total eligible count in the effective batch. This is a declared one-factor study, not a full factorial crossing all choices.

Diagnostics: same-model validation-only scalar temperature search, reliability plots/ECE, closed-answer confusion matrices, category tables, IoU/correctness association and fixed correct/incorrect attention examples. Token09 heads are evaluated on SLAKE test as follow-up evaluations. RAD final refit calibration is deliberately not fitted using inner-model probabilities, because models/vocabularies differ. Cluster bootstrap/sign flips are primary for paired RAD comparisons; exact McNemar is secondary/descriptive because questions within images are correlated.

Demo: suite.ask(image_path,question) loads the frozen target model and encoder, returns a fixed-vocabulary answer and raw probability, and displays attention. No true type/category/answer is an input. It is not a clinical diagnosis tool or calibrated confidence display.

## Outstanding published-model reproduction

Original MEVF and the published PubMedCLIP MEVF/QCR pipelines remain unimplemented in this suite. Do not count the custom domain-pretrained head as either benchmark. Official sources and revisions are verified, but their preprocessing assets, answer dictionaries, model loaders and evaluation code require a separately tested compatibility port. Published author-selected checkpoints and trainval-derived dictionaries must be documented rather than treated as our train-only selected models. This is remaining work, not an assertion that reproduction is impossible.

Sources:
- https://github.com/aioz-ai/MICCAI19-MedVQA
- https://github.com/sarahESL/PubMedCLIP (bdecf3c5a21b68200a02dc05455b3882a23206a2)
- https://huggingface.co/sarahESL/PubMedCLIP
- https://huggingface.co/google-bert/bert-base-uncased (86b5e0934494bd15c9632b12f734a8a67f723594)

## Local verification

Five tests cover grouped folds, train-only vocabulary, safe representation transfer, all baseline/token training interfaces, checkpoint resume, fixed-epoch CV, calibration/confusion/paired-statistic exports and strict domain conversion primitives. Additional integration smoke tests run selection+full refit for six transfer arms, eight baseline paths, and miniature five-fold loops on both dataset paths, then ZIP export. These are synthetic CPU tests, not measured dataset/GPU results. All source modules/notebook cells parse, dictionary literal keys are checked for duplicates, and companion ZIP CRC/hashes match.


## Execution update: notebook 10b transfer

Audit, features and all 18 transfer comparisons completed and are archived with full checkpoints/predictions at `runs/10_completion/transfer_three_seeds/`. All 36 selection/refit fits passed saved-artifact checks. Transfer from the mask-supervised source did not outperform target-only training. Other suite stages are not included in this recovered ZIP; prior printed notebook10 evidence is retained separately and does not substitute for full saved outputs. See the run REVIEW.md for scores and interpretation.


## Execution update: notebook 10c benchmarks

All 24 baseline evaluations are completed and verified, with 36 checkpoints and 48 prediction tables archived at `runs/10_completion/benchmarks_three_seeds/`. This includes frozen BERT, CLIP question-only, image-only and concatenation on both datasets across three seeds. Other stages remain separate. See the run REVIEW.md for results and verification scope.
