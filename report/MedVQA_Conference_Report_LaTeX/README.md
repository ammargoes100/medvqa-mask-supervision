# Conference-style MedVQA report

Open `main.tex` as the main document. Compile with pdfLaTeX twice (bibliography embedded; no BibTeX required). Upload the complete ZIP to Overleaf; the figures/ directory must stay beside main.tex. All figures are included, so no Python execution or training is needed to compile. `main.pdf` is the compiled version.

The report follows the supplied six-criterion rubric. It includes the core model, verified experimental stages, dataset analysis, related work, equations, complexity, reproducibility, statistical results, and explicit scope changes. It is a custom conference-style layout, not an official conference submission template. No page limit was specified in the supplied rubric.

Evidence cutoff: verified notebook11 eight-hour run. No resumed online training results are assumed. Three of six online runs are complete; one stopped after epoch6. Original MEVF and published PubMedCLIP pipeline reproduction are not implemented. Those gaps remain explicit.

`generate_figures.py` documents figure generation and requires the original project run archives, executed from the project root with pandas/NumPy/Matplotlib/Pillow/PyTorch. It is not needed for LaTeX compilation. Statistical tables are transcribed/generated from independently verified archives. Supporting summary CSV/JSON files are included.

The report ZIP is NOT the complete assignment submission: the rubric also requires executable project code and a presentation video in the submission folder. Review your authorship/assistance-disclosure requirements before submission. The portal header says 18 November 2026 23:59, whereas its body says 15 November; the supplied text does not resolve that conflict.
