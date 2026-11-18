# Notebook 06 — controlled sparse mask supervision

Status: Kaggle comparison completed and downloaded outputs verified. Control 78.06%, supervised 78.44%; see ../RESULTS.md for uncertainty and localisation limitations.

Run `notebooks/06_mask_supervision/06_mask_supervision_comparison.ipynb` with T4 and Internet. The exact saved initial notebook-05 checkpoint is supplied separately in `artifacts/notebook_06/notebook_06_assets.zip` to keep the notebook below Kaggle’s 1 MB import limit. Attach it as a Kaggle input dataset. Its SHA-256 and the verified downloaded training allowlist are embedded in the notebook. Checkpoint loading uses `weights_only=True`.

Two arms are rerun in the same session: lambda=0 and preselected lambda=0.1. Both use notebook 05's full-frame resize, CLIP revision, contextual patch extraction, feature precision, model dimensions, initial state, seed, dedicated shuffle generator, optimiser, clipping, batch size and 30-epoch budget. Both select the earliest maximum validation-answer-accuracy checkpoint. No localisation measure influences checkpoint selection. Re-running the control reduces environment confounding; report any difference from the archived 78.06%.

Only 71 reviewed training records contribute KL. Every arm uses all 4,919 records for answer learning. KL is the mean over eligible rows within a batch, weighted by lambda; empty batches contribute zero. There is no oversampling or extra update. This reduction is explicitly different from dividing alignment by all batch rows. Eligible exposure and per-eligible-example training KL are logged each epoch.

Validation localisation uses the frozen direct-question matching rules and technical decoder checks, with no answer-based target choice. These automatically associated validation regions are not clinically or manually verified. Report their count and limitations. KL and top-40-of-196 patch IoU against any-positive mask coverage are descriptive metrics; a fixed prediction size may penalise small targets. Empty localisation subsets produce missing estimates rather than rule changes.

Answer comparison includes 5,000 image-cluster bootstrap resamples and a 10,000-replicate two-sided paired image-cluster sign-flip randomisation test. Questions remain grouped by image. This is exploratory validation analysis with exchangeability assumptions; it does not remove checkpoint-selection optimism or account for training-seed variability.

Outputs include both best heads, their history/predictions/attention, initial weights, model/loss source, configuration, exact allowlist, target tensors, localisation eligibility/results, paired statistics and fixed-example plots. The ZIP excludes the large frozen feature cache and pretrained encoder weights.

Local checks passed for eligible-only KL, empty batches, zero gradients on ineligible rows, expected loss direction, matched initialisation, supervision gradient effects, exact companion checkpoint identity and exact allowlist identity. All notebook code cells parse. Full training and plots completed in Kaggle. Archived at runs/06_mask_supervision/seed42_comparison/. Control checkpoint exactly reproduces notebook 05; predictions and localisation metrics independently checked.
