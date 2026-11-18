# Verified mask-loader repair

Use `notebooks/04_mask_supervision/history/04b_mask_grounding_audit_repaired.ipynb` instead of rerunning the original mask audit. The original and uploaded notebooks are preserved.

Inspected original SLAKE archive at revision `a9083ce6c34ac3ffb17671a605962924d8a8f9e9`, using only English training image IDs and training questions.

The 450 training masks comprise 284 RGB files and 166 RGBA files. Every RGBA file has identical red, green and blue channels and fully opaque alpha. Removing that alpha channel therefore preserves the stored class IDs exactly. The decoder now accepts this verified case and still rejects unequal RGB channels and nonopaque alpha.

Results:

- 328 masks decode with recognised IDs and matching image dimensions.
- Of those, 284 have foreground and 44 are entirely background.
- 122 unequal-channel colour files remain unsupported. A visually inspected example, `xmlab120/mask.png`, contains the source scan with a drawn bounding box and text. It is not an organ-ID grid. No colour-to-class inference was made.
- With the original question rules unchanged, candidates increased from 20 to 76 (1.55% of 4,919 questions). Mask-format exclusions at the question-selection stage decreased to 37, and 10 questions have an empty requested region.

The exact repaired decoder was checked across all 450 training masks. Candidate selection was rerun locally against the original training records. Full PyTorch target generation remains to be rerun in Kaggle. Candidates are not automatically approved, and visual review of a few examples does not validate every association.

The low supervision coverage remains a research-design limitation. Do not turn bounding boxes into segmentation labels or expand question eligibility merely to increase the count. First inspect newly recovered examples and document any further mapping rules using training data only.

Machine-readable results: `artifacts/mask_review/mask_repair_results.json` and `artifacts/mask_review/mask_repair_inventory.csv` (paths from project root).
