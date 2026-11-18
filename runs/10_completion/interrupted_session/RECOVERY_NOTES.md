# Interrupted notebook10 recovery

Original executed notebook and all console text are preserved here with a SHA256 in recovery_manifest.json.

Evidence of stage completion: audit, features, transfer, benchmarks, diagnostics, grid, domain, SLAKE CV, RAD CV. Subsequent stages began, and their export paths are logged. This is execution evidence, not independent verification of underlying files. Online fine-tuning output stops at seed42 / two layers / epoch7; no completed online run is established.

Recovered rendered tables:
- Transfer: all18 displayed final run records. Accuracy can be recomputed from displayed correct/n, but not from absent predictions.
- Benchmarks: first20 of24 records only (all12 SLAKE and first8 RAD).
- Grid: all8 aggregate validation means, not24 per-seed best scores/history.
- Domain: all12 validation records.
- SLAKE CV: first20 of90 records; RAD CV: first20 of90. The remaining folds cannot be reconstructed from intermediate epoch printouts, which deliberately print val None.
- Diagnostics: stage completion indicated; diagnostic files/statistical outputs not embedded.

No new weights, probability tensors, full prediction tables or original output ZIP recovered. A printed path is not an embedded file. Earlier runs02–09 and source assets remain in the local project and are unaffected.

Before rerunning, check for persisted /kaggle/working files or any saved version outputs. User confirms this was live-editor Run All, not Save Version / Save & Run All. If files are gone, no exact checkpoint continuation is possible. Do not fabricate checkpoints or infer full CV means from the first20 rows.

Future workflow: notebook10b limits execution to one experiment stage per saved version, prints every metric record and full result table, and embeds a small summary-only ZIP in the output. Full trained weights still require a downloaded ZIP or saved Kaggle output version. A live-session ZIP alone is not durable. No further run has been started automatically.

New dataset finding: runtime audit reports14 exact image/question/normalised-answer overlaps between RAD train/test, in addition to203 shared images. This is a limitation of the preserved official split and must be disclosed; do not silently remove cases and continue calling it the same evaluation. Exact cross-dataset RGB overlap with SLAKE source training was0.
