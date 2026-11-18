# Training candidate review

All 76 candidate source/overlay pairs were inspected by the assistant. This is provisional visual and semantic quality control for a research pilot, not clinical or expert segmentation validation. No validation examples or answer values were used for these decisions.

The matching rule now accepts only direct location/identification question templates for the supported organs. It rejects relational wording rather than assigning the mentioned landmark as the full target.

## Decisions

- Exclude row 599: asks about an organ to the left of the right kidney. The kidney is a reference landmark, not the sole queried region.
- Hold row 6: isolated region labelled liver; its suitability as whole-organ guidance is unresolved.
- Hold row 3905: generic kidney target contains only one of the visible paired regions; completeness unresolved.
- Hold row 3937: selected region extent uncertain on visual review.
- Hold row 4419: selected region covers a small part of the visible structure; completeness unresolved.
- Retain the other 71 as provisional pilot supervision. No obvious gross image/mask displacement was observed in the gallery; precise boundaries and class semantics are not certified by this review.

The subset contains 56 liver, 5 spleen, 3 kidney, 3 heart, 3 bladder and 1 stomach question. Its size and liver dominance substantially limit what can be concluded about general anatomical grounding. The final experiment must retain all training questions for answer loss and add alignment only for eligible reviewed examples. Do not remove other QA examples from either comparison arm.

## Artifacts

- `artifacts/mask_review/mask_candidate_review.json`: dataset version, exact row/image/question identities, selected IDs, decision and reason.
- `artifacts/mask_review/gallery/review_gallery.html`: all 76 original/overlay pairs, preserving aspect ratio.
- `notebooks/04_mask_supervision/04c_reviewed_mask_pilot.ipynb`: self-contained Kaggle audit and export of the reviewed allowlist. Checks source identities and target validity before exporting.

All code cells parse. The exact new question-template regex was tested against all 76 candidates and additional relational counterexamples. The full Kaggle notebook, including PyTorch target generation for the 71 retained examples, remains to be executed.

Before validation localisation evaluation, freeze and document general eligibility rules separately from this training-only manually reviewed allowlist. If future review revises annotations, record reasons before experiment selection; never use held-out performance to curate targets.
