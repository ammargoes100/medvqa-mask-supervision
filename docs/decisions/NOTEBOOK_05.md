# Notebook 05 implementation and validation

Status: local CPU checks passed and full Kaggle run completed. Downloaded notebook and output ZIP are archived under `runs/05_cross_attention/seed42_lambda0/`. Validation accuracy is 78.06% at epoch 24. See `docs/RESULTS.md` for independently verified scores, attention observations and environment warnings.

The self-contained notebook lives at `notebooks/05_cross_attention/05_cross_attention_baseline.ipynb`. Its custom head is also preserved in `src/medvqa/attention.py`. It uses a single pooled-question query over 196 final contextual CLIP patch vectors. This is a deliberate simplification of the proposal's token-wise bidirectional fusion.

Frozen original CLIP ViT-B/16 uses the same checkpoint revision as notebook 03. Raw patch width is 768, question projected width is 512, and learned attention width is 128. The global class token is excluded. Input images use full-frame bilinear 224×224 resize, no crop, and CLIP normalisation. Patches are cached per unique image in CPU float16 and converted to float32 for head computation. Answer loss uses all English training QA examples. No masks or allowlist are needed for lambda=0.

The initial head state, final selected head, architecture source, vocabulary, full configuration, per-row validation predictions, attention maps, curves and feature index are saved. The small-output ZIP excludes only the large feature tensor cache. It does not contain pretrained CLIP weights or the dataset. The supervised comparison must load the same initial head and reproduce all training settings rather than fine-tuning the selected lambda=0 head.

Local checks via `python3 tests/test_attention.py` passed: output shapes; attention probability sums; gradients through query/key/value; an independent reconstruction of the attention/context/classifier formula; consistent behaviour under patch permutation; question sensitivity; synthetic tiny-subset overfit; checkpoint roundtrip; exact agreement of notebook and module class definitions. The system Python warned that NumPy is absent, but these torch-only checks completed successfully. This is not a complete notebook execution.

The notebook separately runs a real-feature eight-example overfit check on Kaggle before its main training run. It resets the main seed/model afterwards and saves initial weights. A failure in that check should be investigated, not bypassed silently.

Limitations: one seed, validation checkpoint selection, globally mixed CLIP patch information, full-frame aspect distortion, pooled question representation and no mask supervision yet. Notebook 03's score is not a controlled architecture comparison because its centre-crop preprocessing differs. Lambda comparisons in the next experiment must keep the new preprocessing fixed.
