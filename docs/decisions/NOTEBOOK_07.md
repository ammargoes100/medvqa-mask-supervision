# Notebook 07: frozen final test evaluation

Status: full Kaggle test evaluation completed and verified. Frozen assets/protocol/source match exactly. Predictions, attention/localisation and paired statistics independently checked. See ../RESULTS.md for final results and limitations.

## Run

1. Import notebooks/07_final_evaluation/07_final_test_evaluation.ipynb (about 38 KB).
2. Upload artifacts/notebook_07/notebook_07_assets.zip as a Kaggle input dataset and attach it. Do not import this ZIP as a notebook. Either zipped or extracted input files are supported.
3. Enable T4 GPU and Internet. Run all cells in order.
4. Download 07_final_test_outputs.zip and the executed notebook. The final cell creates a link relative to /kaggle/working to avoid the previous link-path problem; the ZIP is also in the Kaggle output files panel.

## Frozen protocol

NOTEBOOK_07_PROTOCOL.json records exact hashes before test execution. The two notebook06 checkpoints (validation-selected epochs 24 and 27) are evaluated without training or changing the 220-answer vocabulary. Primary outcome is supervised-minus-control English test accuracy. Secondary scores include open/closed accuracy, macro-F1, categories and automatic mask alignment using unchanged rules. Both models are reported regardless of outcome. Image-cluster bootstrap and randomisation use the same counts and seed as notebook06. Neither captures training-seed variability.

Full-frame geometry, pinned encoder/data revisions and feature precision match training. Train and validation image-path separation from test is checked. Unknown answers count as incorrect. No test-based checkpoint selection or tuning is permitted by this protocol. This evaluates only the two custom attention models; earlier baseline numbers remain validation results and must not be mixed into a test leaderboard.

Outputs preserve protocol, frozen assets, predictions, attention, metrics, split audit, dataset hashes, environment, eligibility records, targets, fixed-example plots and paired statistics. The large feature cache is omitted from the downloadable ZIP.
