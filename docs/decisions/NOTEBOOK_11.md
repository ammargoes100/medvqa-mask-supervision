# Consolidated remaining experiments

User requested one notebook instead of successive stage notebooks. Created 11_remaining_experiments.ipynb with a single hash-verified 49 MB asset ZIP, including source09 weights and verified transfer/baseline diagnostic inputs. Diagnostics, grid, domain, SLAKE CV, RAD CV and online are queued without reducing folds/seeds/epochs. No prior transfer or baseline retraining.

Archives are atomically replaced after stages and approximately every 30 minutes at fit/epoch boundaries. The default eight-hour soft budget stops at these boundaries; it cannot prevent platform timeouts. Resume requires preserving and attaching the output ZIP. Feature caches are regenerated in fresh sessions. Frozen fits resume at completed-fit boundaries; newly modified online fine-tuning saves model/encoder updates/optimizer/RNG/history each epoch and resumes at the next epoch. Real GPU resume is not locally validated.

The queue records independent stage failures and continues; final checklist never represents a failed or unimplemented objective as complete. Original MEVF and published PubMedCLIP pipeline compatibility/preprocessing remain unimplemented. Official scripts inspected: MEVF test filters freeform questions and relies on published vocabularies/pretrained assets; PubMedCLIP requires separate dictionary/embedding/image assets and BAN/QCR architecture. No custom-head substitute or literature score is called a reproduction. Report/video are outside this experiment notebook.

Validation: notebook and all bundled Python syntax parse, ZIP CRC and 674 file hashes match; five existing synthetic suite tests pass. Full Kaggle workload and new online epoch resume remain to be checked with executed outputs.

## Execution update

Eight-hour run archived at runs/11_remaining/eight_hour_run/. Diagnostics, both 90-fit CV studies, 24-fit grid study and 12-fit domain comparison completed. Verified 216 completed frozen fits / 240 prediction tables. Online paused at configured budget with 3 completed fits and seed43/layers4 at epoch6. Resume payload inspected; real GPU continuation remains pending. See REVIEW.md for results and remaining scope.
