# Med-VQA: our working project guide

## The research question
Does explicitly teaching question-guided attention to match an appropriate anatomical mask improve answer prediction, compared with the same model without that teaching signal?

The result may be positive, negative or mixed. A well-controlled experiment and clear explanation matter more than promising an improvement.

## Start here
1. Import `notebooks/00_foundations/00_learn_the_building_blocks.ipynb` into Kaggle. Select a T4 accelerator if available. Run cells individually. This lesson can also run on CPU and needs no downloads.
2. Explain its seven comprehension questions in your own words.
3. Import notebook 01 and enable Internet, or attach a local official SLAKE copy. Run the annotation audit. Save its output manifest and counts.
4. Next we inspect real images and masks before implementing a baseline.

The notebooks use one device. Two visible GPUs do not automatically combine memory. We will measure memory/runtime on an actual session before choosing a larger experiment budget.

## Vocabulary and how it fits
- **Example:** an image, question and correct answer. Eligible training examples also have an associated region target.
- **Tensor:** a numerical array. Images, embeddings and attention weights are tensors.
- **Encoder:** a neural network that transforms an input into useful numerical features.
- **Embedding:** a vector representation of input content. Its entries are learned features, not necessarily named human concepts.
- **ViT:** a vision transformer. It splits an image into patches and processes patch representations.
- **CLIP:** an image/text model pretrained to associate images with text. It is not by itself our answer classifier.
- **Self-attention:** tokens within one sequence exchange information.
- **Cross-attention:** one sequence queries another; here question features query image patches.
- **Classifier:** maps combined features to scores over training answer classes.
- **Segmentation:** assigning anatomical labels to pixels. A mask supplies spatial training targets; our model need not become a full segmentation system.
- **Loss:** a numerical penalty used for learning. Cross-entropy teaches answers; KL alignment teaches attention.
- **Gradient:** the sensitivity of loss to a parameter. Backpropagation computes gradients.
- **Optimiser:** updates parameters using gradients.
- **Epoch:** one pass through the training examples. A batch is a smaller group used for one update.
- **Overfitting:** learning training-specific patterns that fail on held-out examples.
- **Transfer learning:** adapting previously learned representations to a new task or dataset.
- **Ablation:** remove one component while holding other choices fixed to measure its contribution.

## Model and training
Image -> vision encoder -> patch vectors.
Question -> text encoder -> question vectors.
Question vectors query patch vectors -> attention weights -> visual context.
Visual context and question information -> classifier -> answer scores.

During training, answer labels supervise predictions. Eligible masks supervise attention. At inference, neither answers nor masks are inputs.

Start with `L = L_answer + lambda * L_attention`. Average alignment only over eligible examples; use zero alignment if a batch has none. Record eligibility coverage. Use a single answer head initially.

Use attention from the same computation that produces the answer context. Do not create an unrelated heatmap and claim it explains the prediction. Attention overlap measures localisation agreement, not causal faithfulness.

## Corrections and unresolved assumptions
- The official PubMedCLIP repository lists ViT32, RN50 and RN50x4 checkpoints. Do not assume there is a PubMedCLIP ViT-B/16 checkpoint. A practical initial design is original CLIP ViT-B/16; any later checkpoint comparison must state architectural differences.
- For a 224-pixel image and 16-pixel patches the grid is 14 by 14. Patch hidden dimensions and CLIP's projected embedding dimension are different concepts; inspect actual tensors before wiring layers.
- SLAKE closed questions include nonbinary choices. Routing all closed questions to yes/no is invalid. Routing is deferred.
- The official SLAKE page notes release changes and includes knowledge-based questions. Audit observed counts, masks and question eligibility rather than assuming all questions can be grounded spatially.
- Verify mask values against the supplied label mapping. Do not infer class IDs from colours. Use identical spatial transforms for image and mask; resizing or cropping only one misaligns supervision.
- An organ mask is not automatically a lesion mask. An abnormality question may require another region. Empty, absent, ambiguous and multi-organ targets need explicit rules. Do not use the correct answer as an inference-time input or a held-out localisation selector.
- Build answer vocabulary on training data. Report unseen validation/test answers as a classification limitation and count them as incorrect for full-set accuracy.
- Audit image overlap and duplicates. Use image-grouped development folds; patient grouping is preferable if identifiers exist. Official benchmark splits may measure a different generalisation setting.
- Novelty claims and literature scores remain unverified. Do not claim this is the first medical attention-supervision method without a literature review.
- Fifteen runs for every method plus hyperparameter sweeps are not an established T4 budget. Time one representative training run first.

## Milestones and evidence
1. Foundations: explain notebook 00 and modify its toy mask successfully.
2. Data audit: version, split counts, answer coverage, image overlap, valid image paths, mask labels and example overlays.
3. Baselines: majority answer, question-only, then frozen image/text concatenation. Log validation metrics and resources.
4. Cross-attention: verify shapes and normalised weights; overfit a tiny training subset to check the implementation.
5. Spatial supervision: matched experiments with lambda=0 and lambda>0, same initial weights, splits and training budget. Select hyperparameters on validation only.
6. Evaluation: overall/open/closed accuracy, macro-F1 with a documented label convention, category breakdowns, localisation on eligible examples, and failures. Repeat feasible configurations with several seeds. Do not treat correlated folds/seeds as independent samples.
7. Transfer: matched SLAKE-pretrained models with/without alignment, then identical VQA-RAD fine-tuning. Derive the VQA-RAD head from its training vocabulary.
8. Report: methods, actual compute, limitations, results and reproducible configuration/checkpoints. Use final test evaluation only after choices are fixed.

## Working rhythm
For every new component: explain the concept, inspect tensor shapes, run a small example, implement it, check the output, then describe what was learned. Keep a log of decisions and failed experiments. Do not jump from a successful toy example to a claimed medical result.

## Primary sources checked
- SLAKE authors: https://www.med-vqa.com/slake/
- Author-linked data and actual files: https://huggingface.co/datasets/BoKelvin/SLAKE/tree/main
- PubMedCLIP checkpoint architectures: https://github.com/sarahESL/PubMedCLIP/blob/main/PubMedCLIP/README.md
- Original CLIP: https://github.com/openai/CLIP
- Kaggle notebook documentation: https://www.kaggle.com/docs/notebooks
