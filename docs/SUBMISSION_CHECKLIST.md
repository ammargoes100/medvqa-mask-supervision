# Submission checklist — due 15 November 2026, 23:59

Source: `references/assessment/final_project_requirements.txt`. Confirm portal timezone if it is not shown. Required deliverables: code, report and presentation video, placed in a single submission folder. No report length or video duration is specified in the supplied text.

## Rubric priorities

- [ ] Dataset (20%): describe SLAKE multimodality, split counts and limitations; plot answer/category/modality distributions and mask coverage. Existing tables and image examples are useful but do not replace the distribution analysis.
- [ ] Method (20%): custom patch attention and mask-supervised comparison are complete; explain selection, mechanism, strengths and drawbacks.
- [ ] Literature (10%): verify sources; cover history, research gap, prior methods, current state of the art, contribution and limitations. Do not assert first-ever novelty without evidence.
- [ ] Benchmarks (20%): present at least three clear benchmark methods with selection rationale and distinguishing ideas. Existing learned baselines: mean-word-embedding question-only, CLIP question-only, CLIP concatenation. Majority answer is an extra sanity check. Include unsupervised attention as the essential ablation. Match preprocessing where claiming an architecture-only comparison.
- [ ] Implementation (20%): reproducible code, dependencies, step explanations, compute/memory analysis and limitations. Implement the custom attention/fusion/loss explicitly in PyTorch; distinguish this from pretrained CLIP. Instructor interpretation of 'from scratch' is not established by the rubric alone.
- [ ] Results (10%): numerical comparisons, appropriate metrics, plots, error analysis and a paired statistical test accounting for shared images. Repeated-seed evidence is desirable within compute budget; avoid treating correlated QA examples as independent.

## Required packaging

- [ ] Final code and runnable instructions, with required assets or verified download routes.
- [ ] Report with verified citations, methods, results and limitations.
- [ ] Presentation materials and recorded presentation video.
- [ ] Final submission folder with only relevant deliverables, not the entire dataset/workspace/history.
- [x] Check downloaded checkpoints/results; preserve versioned experiment outputs (05, 06 and 07).
- [ ] Verify full execution from a clean session.
- [x] Freeze development choices before final test evaluation (NOTEBOOK_07_PROTOCOL.json; final evaluation completed unchanged).
- [ ] Upload and verify submission receipt before deadline.

## Scope decision

Prioritise the controlled mask-supervision experiment, three existing learned baselines, statistical/visual analysis, report and video. The rubric does not explicitly require VQA-RAD transfer, routing or the original large CV grid. Describe omissions from the proposal honestly; additional instructor requirements may still apply.

## Working sequence

12 Nov: implement attention baseline and supervision arm with matched settings; begin report structure and literature verification.
13 Nov: run the pilot comparisons, save predictions and checkpoints, diagnose failures.
14 Nov: finalise choices, evaluate, plot results, conduct paired analysis and draft report/presentation.
15 Nov: finish report, record presentation, verify code/package and submit before 23:59 with buffer.

This is a target schedule, not a runtime guarantee. A negative or small effect remains a valid research result if the experiment is sound and honestly analysed.

## Verified experiment completion

- [x] Notebook08: five seeds per lambda arm, image-only and trained-uniform controls, uniform inference intervention, exact chance-IoU reference.
- [x] Repeated-seed uncertainty and exact paired signed-rank test verified (p=0.375).
- [x] Benchmark status distinguishes validation, original test and exploratory follow-up test results.
- [ ] Report, literature review and video remain. Original 02/03 test scores unavailable; do not fabricate them.
