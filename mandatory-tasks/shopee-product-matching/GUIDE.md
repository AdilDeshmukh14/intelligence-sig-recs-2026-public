# Shopee Product Matching: execution and design

## Scope and requirements

This task permits pretrained models, libraries and reasonable non-neural image representations. It does not prescribe a network, split or named numerical metric. We use the exact official Shopee data and implement all four stages: exploration, text matching, image matching and multimodal fusion. All official readme.md files remain untouched. Their suggested PartA/PartB/PartC/Finale layout is adapted to the repository's existing Part_A/Part_B/Part_C/Final folders. Each contains notebook.ipynb and separate ANALYSIS.md; Final also contains report.pdf. No optional contrastive training, ANN search or architecture sweep is attempted.

## Data and split

Extract the official shopee-product-matching.zip outside the Git checkout. Expected contents: train.csv, test.csv, sample_submission.csv, train_images/ and test_images/. Every referenced image must exist and decode; a missing or corrupt image aborts the run instead of silently substituting a blank image. No labels or posting IDs enter the representation.

The full labeled training table is retained, with approximately 60/20/20 of independent components assigned to training/validation/test using NumPy seed 2026. Components link equal label_group, identical image bytes (SHA256), or identical normalized title. Linking duplicates prevents them crossing partitions, even when group labels disagree. Components are formed only for partitioning, not to infer matches. Row proportions can differ from component proportions. Gold matches are always label_group equality, not component membership. Split IDs remain in external artifacts.

Titles are Unicode NFKC-normalized, case-folded and whitespace-collapsed. We do not remove digits because model numbers and variants matter. TF-IDF vocabulary and IDF fit only training titles. Transform validation/test without refitting. Image descriptors have no fitted parameters. Supplied image_phash is an optional inference feature, not a target. Kaggle's public three-row test set has no labels and is used only to produce a format-valid submission.csv; no leaderboard score is claimed.

## Fixed experiment set

Text baseline: word-unigram TF-IDF. Experiment 1 adds word bigrams. Experiment 2 uses character-within-word 3-5 grams. Each uses min_df=2, max_features=30,000, sublinear TF and L2 normalization. Character features test spelling robustness; bigrams test phrase specificity. Cosine similarity is a sparse dot product.

Image baseline: 16 bins per HSV channel, 48 dimensions. Configuration 2 concatenates this with 4x4 RGB spatial means, 96 dimensions. Configuration 3 additionally includes the upper 8x8 grayscale DCT coefficients excluding DC, 159 dimensions. Each block is unit-normalized before concatenation; the final vector is normalized. RGB images are EXIF-transposed and resized to 64x64; the spatial grid is 4x4 and grayscale DCT input 32x32. Constant-image DCT blocks safely remain zero. These descriptors test color, layout and coarse shape, not semantic object identity. No model weights are downloaded.

Choose text and image configurations by their validation matching F1. Multimodal baseline is 0.5 text cosine + 0.5 image cosine. Controlled experiment 1 changes text weight to 0.75. Controlled experiment 2 keeps equal weights but sets similarity to 1 for equal nonempty image_phash. Text-only/image-only/fusion/hash-fusion provide the ablation. The final fused configuration is chosen by validation F1, never test performance. Equal scores use stable model insertion order; equal threshold scores favor the higher threshold.

Threshold grid is fixed at 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90 and 0.95. Every validation grid point reports F1, precision, recall and FP/FN counts. Test comparisons use only the already selected threshold. These are the required controlled experiments, not a broad optimization search.

## Predictions and metrics

Each query retrieves every gallery listing at or above its threshold, always including itself. The gallery is its complete local split. No top-K cap, sampled negative set or transitive graph closure is used. Each true set contains all same-label_group listings in that gallery. Primary metric is mean per-listing set F1: 2 times intersection size divided by predicted size plus true size. Report on a 0-1 scale. Self-only is shown explicitly because it has nonzero F1.

Supplemental micro pair precision/recall/F1 exclude self and count directed pairs; FP/FN counts use the same directed convention. Zero-predicted-positive precision is defined as zero. All similarities are computed in 256-query blocks, keeping memory bounded rather than allocating a square matrix for every training listing. This is still quadratic retrieval within each evaluation gallery. Test is evaluated once per fixed comparison after all validation choices are saved. The three public Kaggle rows are a separate unlabeled format check.

## Files and outputs

- src/matching.py: representations, split isolation, score fusion and metrics.
- src/run.py: complete data checks, fitting, selection, comparisons and output pipeline.
- src/reporting.py: notebooks populated from real results, plots, image examples, error tables and PDF.
- src/test_matching.py: six tests covering preprocessing, image shapes/finite values, duplicate-safe splits and seed, known metric values, blockwise scores and hash fusion.
- Part_A: audit, distributions, examples of same groups and difficult cases.
- Part_B: text results, validation threshold curves, TP/FP/FN examples.
- Part_C: image results, threshold curves, image errors and top-4 visual neighbors for four fixed queries.
- Final: component ablations, fixed fusion experiments, selected configuration, errors, public submission.csv, environment/source hashes and report.pdf.

Errors are selected deterministically in row order, not chosen for an attractive narrative. Green labels on image sheets mean same ground-truth group as the first image; red means a different group. Error CSVs state predicted match, correct match, similarity, threshold, shared title words, a cautious interpretation and a possible improvement. Visual-review notes distinguish observed evidence from proposed causes. Labels supplied by the dataset are treated as ground truth even when a pair looks similar.

## Reproduce

From the repository root in PowerShell (supply explicit external paths on a fresh checkout):

```powershell
& './mandatory-tasks/shopee-product-matching/reproduce.ps1'
```

On another machine, install requirements.txt and supply paths:

```powershell
.\reproduce.ps1 -PythonPath 'C:\venv\Scripts\python.exe' -DataDirectory 'C:\data\shopee' -ArtifactsDirectory 'C:\runs\shopee-artifacts' -OutputDirectory 'C:\runs\shopee-results'
```

Or use the portable Python entry points from the task directory:

```text
python -B src/test_matching.py
python -B src/run.py --data-dir /external/shopee --artifacts-dir /external/new-artifacts --output-dir /external/new-results
```

The output directory must be new. Default PowerShell runs create timestamped external directories. For exact reproduction use a new artifact directory too: an existing image feature cache checks filenames but assumes source image bytes are unchanged. No downloading or account access is required once the official data is extracted. Notebooks include core executable definitions plus recorded results and re-display cells; run the pipeline to regenerate experiments. Windows Arial is used for plots when available, otherwise Pillow's default font. No GPU is required. BLAS threads are limited to two.

Keep the raw dataset, feature arrays, vectorizers, split IDs and full test-match lists outside Git. Submit source, requirements, notebooks, modest contact sheets/aggregate results, documentation and report.pdf. Report tables can be regenerated from saved artifacts without rerunning model selection. No files from Tasks 1 or 2 are used or modified.

## Attribution and limitations

Dataset: official Kaggle Shopee - Price Match Guarantee, https://www.kaggle.com/competitions/shopee-product-matching/data. Standard primitives come from NumPy, pandas, SciPy (DCT), scikit-learn (TF-IDF), Pillow, ReportLab, joblib and threadpoolctl. No external end-to-end solution, pretrained weights or competition notebook is copied.

This is a minimum complete, CPU-conscious experiment, not a strong semantic image model. A single group/component split does not establish statistical robustness. Local galleries differ from Kaggle's hidden test distribution. Short/noisy titles, synonyms, variants and visually similar packaging remain difficult. Improvements belong to future validation-only work; avoid reacting to final test errors by retuning and re-reporting on the same test.
