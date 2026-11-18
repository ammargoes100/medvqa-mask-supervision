# Methodology and project progression

## 1. Objective and scope

Test whether anatomical mask supervision improves question-guided visual attention and answer prediction. The implemented system currently classifies answers from a training-derived vocabulary; it does not generate free-form explanations. This is a course research prototype, not a clinically validated system.

The proposal is preserved in `references/proposal/`. It records the original plan, not a claim that every planned method or assumption has been implemented or verified.

## 2. Data and evaluation discipline

Use author-linked SLAKE revision `a9083ce6c34ac3ffb17671a605962924d8a8f9e9` and its official splits. The executed runs use 4,919 English training QA records on 450 images and 1,053 validation records on 96 images. No image paths overlap between these splits; patient identity and duplicate image content have not been fully audited.

Lowercase answers and collapse whitespace. Build the answer vocabulary from training labels only: 220 classes. Report unseen validation answers as incorrect, not omitted. Answer-vocabulary coverage is 99.72% of validation records.

Training updates weights. Validation chooses checkpoints and guides development. Final test labels remain untouched. Therefore all current accuracy numbers are validation development results, not final test estimates.

Report overall, open/closed and category accuracy, plus macro-F1. Existing code computes macro-F1 over the union of true and predicted validation labels. Record this convention; do not silently change it between experiments.

## 3. Completed experiment A: question-only reference

Notebook 02 uses randomly initialised word embeddings, averages non-padding token vectors and trains a small answer classifier. It ignores word order and pixels. This is a simple diagnostic reference, not the proposal's BERT baseline.

Fifteen epochs, seed 42; best validation accuracy at epoch 15. Result: 54.89%. Majority-training-answer reference: 17.28%.

## 4. Completed experiment B: frozen CLIP feature fusion

Notebook 03 uses original OpenAI CLIP ViT-B/16, with pretrained encoder weights frozen. Each image and question yields a normalised 512-dimensional vector. Concatenating them produces 1,024 classifier inputs.

Compare a CLIP question-only control (zero image half) with a CLIP image+question classifier. Use the same head architecture, initialisation seed, training-order seed and training budget. Select the best validation checkpoint separately. Both selected epoch 28 in a 30-epoch run.

Question only: 56.22%. Image+question: 71.79%. The 15.57-point difference is the relevant matched comparison; comparing only against notebook 02 would confound the text encoder change with adding image information.

Replacing validation images with mismatched images reduced multimodal accuracy to 41.84% on average over five assignments. This establishes sensitivity to image pairing, not anatomical grounding or causal faithfulness.

## 5. Completed data preparation: anatomical target pilot

Original audit 04 rejected all RGBA masks. Audit 04b accepts them only when RGB channels are identical and alpha is fully opaque, preserving label IDs. Local archive checks and Kaggle outputs agree: 284 nonempty masks, 44 empty masks and 122 unsupported colour files among the 450 training images. Do not turn arbitrary overlay colours into anatomical labels.

Initial rules proposed 76 question–mask associations. Review removed one relational question, where a mentioned kidney is only a landmark, and held four uncertain annotation-extent cases. Notebook 04c exported 71 provisional examples on 71 images. The selected subset contains 56 liver, 5 spleen, 3 kidney, 3 heart, 3 bladder and 1 stomach questions.

The reviewed subset is about 1.44% of all training questions and is strongly liver-dominated. It supports a limited pilot; it does not justify claiming comprehensive medical grounding. The review is visual/semantic research QC, not expert clinical annotation certification.

No answer values were used to choose mask regions. Selection identities and reasons are recorded in `artifacts/mask_review/mask_candidate_review.json`.

## 6. Experiment C: patch attention (completed baseline run)

Notebook 05 implements a single pooled-question query over 196 frozen CLIP patch vectors, using the same attention weights to form the visual context used for answering. This simplifies the proposal’s token-wise bidirectional attention. Preserve spatial patch positions and make tensor dimensions explicit. Do not use an unrelated heatmap as an explanation of the classifier.

First train this architecture with answer loss alone. Verify forward shapes, gradients, normalised attention and a tiny-subset overfit check. Match image/mask geometry exactly before adding supervision.

Notebook 03 uses CLIP centre-crop preprocessing. The mask demonstration uses full-frame 224×224 resizing. Notebook 05 adopts full-frame 224×224 bilinear image resize without cropping, followed by CLIP normalisation. The supervised arm must use that same image transform and the reviewed nearest-neighbour mask resize. Those earlier pipelines must not be mixed. A cross-attention versus concatenation comparison also needs matched preprocessing to isolate architecture.

## 7. Experiment D: controlled mask supervision (completed and verified)

Notebook 06 compares the same patch-attention architecture with lambda=0 versus a preselected lambda=0.1, rerunning both arms in one session from notebook 05’s exact initial checkpoint. Match initialisation, split, preprocessing, training order/budget and checkpoint-selection rule. Both models learn answers from all 4,919 training questions. Only the reviewed 71-example subset contributes the additional mask loss.

The mask target is a nonnegative 14×14 distribution derived from transformed anatomical coverage. Skip empty/unsupported targets. Calculate alignment only over eligible examples and document how its batch average is weighted; sparse supervision means many batches may contain no targets. If a dedicated supervised sampler is introduced, preserve matched answer exposure and document the change.

Training objective: answer cross-entropy + lambda × KL(target mask distribution || predicted attention). Mask supervision is a training signal; inference receives only image and question.

Freeze general question-eligibility rules before validation localisation assessment. The manually reviewed training allowlist is not a validation selection procedure. Define any threshold used for IoU and report eligible sample counts. Attention agreement does not prove faithfulness.

## 8. Planned final evaluation and reporting

Repeat feasible configurations across seeds after a working pilot. Do not claim statistical significance from the current single runs. Preserve paired predictions and account for multiple QA records per image when estimating uncertainty; do not treat correlated folds or examples as independent without justification.

After development choices are fixed, evaluate the held-out test set. SLAKE-to-VQA-RAD transfer, routing, additional published baselines and wider hyperparameter sweeps remain unimplemented proposal items. Derive any VQA-RAD answer head from its training vocabulary if transfer is attempted.

## 9. Proposal corrections and limits

- The released PubMedCLIP architectures inspected did not establish the proposed ViT-B/16 checkpoint; current code uses original CLIP.
- Closed SLAKE questions are not all yes/no. No binary routing head is implemented.
- Masks are not usable on every training image, and reviewed question-level supervision coverage is much smaller than assumed in the proposal.
- Dataset annotation quality, mask coverage and medical transfer remain limitations.
- Novelty claims and literature benchmark comparisons require a separate source-checked review.
- Notebook 05 has executed successfully: 78.06% validation accuracy at epoch 24, with lambda=0. Notebook 06 has now completed alignment training and exploratory paired validation analysis (see RESULTS.md). Notebook 07 final-test results are now verified (see RESULTS.md); transfer evaluation remains outside the completed scope.
