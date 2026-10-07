# DLRM implementation and interview guide

## Requirements and scope

The official task asks for the core DLRM architecture from scratch, the same CTR dataset and split/seed/metrics as Neural CTR, at least one ablation, training cost and parameter/memory discussion, calibration where possible, paper notes and a comparison across all three recommender stages. This folder supplies those deliverables. No pretrained recommendation weights or ready-made DLRM package is used. No CF or Neural CTR file is edited; no other recruitment task is attempted.

The task does not mandate numerical hidden widths, embedding dimension, optimizer or epoch count. We choose small widths and retain the Neural CTR training/selection policy to make the comparison understandable.

## Dataset and shared preprocessing

Use the existing supplied `train.csv` and `test.csv` from `dataset (tasks 2 and 3).zip`. There are 13 named numerical fields, `integer_feature_1` through `integer_feature_13`, 26 categorical fields, `categorical_feature_1` through `categorical_feature_26`, and binary target `label`. No feature semantics beyond those provided names are inferred.

The split is exactly Neural CTR's stratified 80/20 split of the 40,000 training rows, seed 2026: **32,000 training, 8,000 validation, 10,000 original test**. Training and validation contain 1,024 and 256 clicks respectively. Raw CSVs remain outside Git and are never rewritten.

We import the existing `Preprocessor`, CSV parser, metric functions, seed helper and plot writers from `02_NeuralCTR/run_ctr.py` without changing that file. We do not import its model or weights. Preparation re-fits only on the training rows and verifies exact equality against the completed CTR run's saved split indices and preprocessing JSON. Input hashes must also match. This makes differing preprocessing an error rather than an invisible experimental change.

Numerical preprocessing: training median imputation; signed `log1p` transform to handle skew and negative values; training mean/std scaling; 13 missing indicators. Thus the bottom MLP receives **26 inputs derived from the original 13 fields**. Categorical vocabularies are per-field and training-only: missing index 0, rare/unseen index 1, unique IDs for categories seen at least twice. No label-derived category statistics, oversampling or new dataset is used.

Duplicate feature rows and cross-split overlaps are checked before training. Detailed unchanged feature distributions, cardinalities and missing counts remain in [Neural CTR's feature statistics](../02_NeuralCTR/results/feature_statistics.csv); this run's exact-match checks and hashes are in `results/data_audit.json`.

## Architecture and data flow

For embedding dimension d, batch size B:

| Stage | Operation | Output shape |
|---|---|---|
| Bottom MLP | `Linear(26,32) -> ReLU -> Linear(32,d) -> ReLU` | B × d |
| Embeddings | 26 independent table lookups, each width d | 26 tensors of B × d |
| Feature stack | Dense vector first, then all 26 categorical vectors | B × 27 × d |
| Interaction | Unique off-diagonal pairwise dot products | B × 351 |
| Dense skip | Concatenate bottom output with interactions | B × (d+351) |
| Top MLP | `Linear(d+351,64) -> ReLU -> Linear(64,32) -> ReLU -> Linear(32,1)` | B × 1 |
| Probability | Sigmoid applied only for prediction/metrics | B |

Each embedding table has a vocabulary-dependent row count, including missing and rare/unseen rows. Embeddings are initialized randomly with normal standard deviation 0.05; MLP weights use ordinary PyTorch initialization. The output intercept starts at the training click-rate log-odds. This is a training-derived scalar, not pretrained information.

### Explicit interaction formula

Let `f_0` be the bottom MLP vector and `f_1,...,f_26` the categorical vectors. For every `0 <= j < i <= 26`:

`interaction(i,j) = sum_{k=1..d} f_i[k] * f_j[k]`.

There are `27*26/2 = 351` such pairs: 325 categorical–categorical pairs and 26 dense–categorical pairs. Compute `G = F @ F.transpose(1,2)` with batched matrix multiplication; extract the strict lower triangle in a fixed row-major order. The diagonal and symmetric duplicates are excluded. The interaction module itself has no learnable weights; its inputs are learned.

The top MLP receives `[f_0, interactions]`. Keeping the dense skip path allows numerical signals to affect predictions directly as well as through cross-feature terms. This is not attention: there is no softmax, query/key projection or normalization of interaction scores.

For vectors `[1,2]`, `[3,4]`, and `[-1,2]`, extracted interactions are `[11,3,5]` in order `(1,0),(2,0),(2,1)`. This exact example is tested.

### Why this can help

CF matrix factorization predicts a user–item preference using one pair of vectors and biases. DLRM can use numerical context and many categorical fields. Compared with the vanilla CTR MLP, it explicitly exposes vector compatibility scores instead of requiring the hidden network to learn all such structure from concatenated coordinates. These are potential inductive-bias benefits, not a guarantee of higher accuracy. See `FINAL-COMPARISON.md` for what the actual experiments show.

## Training, selection and test isolation

Use unweighted `BCEWithLogitsLoss`, Adam learning rate 0.001, weight decay 0.00001, batch size 512, maximum 25 epochs, early-stopping patience 4, CPU float32 and two PyTorch threads. Python, NumPy and PyTorch seeds are fixed to 2026, with deterministic algorithms. Training shuffles follow the same dedicated generator policy as Neural CTR.

For every batch:

1. Numerical features pass through the bottom MLP; categorical IDs select embedding rows.
2. The interaction stage constructs dot products. The top MLP produces one logit per impression.
3. Binary cross entropy compares the logit to the click label; its internal sigmoid computation is numerically stable.
4. `loss.backward()` applies the chain rule through the top MLP, interactions, bottom MLP and embedding tables.
5. `optimizer.step()` updates parameters after gradients have been reset for the batch.

For interaction `s=f_i dot f_j`, `ds/df_i=f_j` and `ds/df_j=f_i`. Every vector receives contributions from its multiple pairings. The bottom representation also receives gradients through the direct skip path. Repeated category IDs accumulate gradients into the same row. Adam weight decay can update rows independently of whether a lookup participated in the current batch.

Validation runs without gradient updates. Restore the epoch with lowest validation log loss. Select the final required DLRM only among dot-product configurations. The concatenation trial is an explanatory ablation; even if it scores better, it cannot replace the required interaction architecture silently.

Choose the threshold using the same validation-F1 grid as Neural CTR: 0.01 through 0.99, lowest threshold wins ties. Persist the selection and save/reload the checkpoint, verifying identical validation predictions. Then call final test inference **once**. All test metrics and calibration/PR plots reuse that vector; ablations receive validation scores only. No refit on train+validation and no new test-driven experiments are performed.

## Three predeclared experiments

| Experiment | Dimension | Interaction | Top input width | Purpose |
|---|---:|---|---:|---|
| dot_d4 | 4 | 351 pairwise dots + dense skip | 355 | Small DLRM baseline |
| dot_d8 | 8 | 351 pairwise dots + dense skip | 359 | Effect of representation dimension |
| concat_d4_ablation | 4 | Concatenate 27 vectors, no explicit dots | 108 | Replace interaction stage with simpler feature combination |

The d4 dot and concatenation models start with identical bottom-MLP and embedding values. All models use the same training policy and data. The ablation changes top input width and hence parameter count; it is not parameter-matched. The d8 trial also changes bottom output width and embedding capacity, so it measures the complete dimension choice, not a single isolated scalar effect. No excessive search is performed.

## Metrics, cost and memory

Report ROC-AUC, AP (primary PR-AUC convention), trapezoidal PR-AUC, log loss, accuracy, F1, precision, recall, Brier score and row count. Include threshold 0.5 and the validation-selected threshold. The threshold changes classification metrics, not ranking/log-loss metrics. AP is especially useful at approximately 3.2% clicks; high accuracy alone is not evidence of useful prediction.

Each experiment records parameter and embedding counts, runtime, selected/stopping epochs and training/validation histories. Parameter storage is `4 * parameter_count` bytes in float32. A first-order training estimate is `16 * parameter_count` bytes for weights, gradients and two Adam moment tensors; activations, best-checkpoint copy, other live models, tensors, allocator and Python overhead are additional. This is an analytical estimate, **not measured peak RAM**.

The implementation materializes a full 27×27 Gram matrix per example: at batch 512 this is **1,492,992 bytes (~1.42 MiB)**, plus the extracted interaction tensor. Complexity is O(B F² d) for F feature vectors; embedding storage grows with vocabulary sizes and d. This is acceptable here but large vocabularies dominate production memory. We do not implement distributed embedding sharding or claim production scalability.

Equal-count reliability plots are descriptive calibration checks; no recalibration is fit on test. Plot files are standalone SVG. See `results/RESULTS.md`, `REVIEW-NOTES.md` and `FINAL-COMPARISON.md` for the observed results and limitations.

## Reproduction and tests

Dependencies are the unchanged Neural CTR requirements. Actual Python/package versions and hardware are recorded in `results/environment.json`. No additional package installation or shared dependency change is necessary on this machine.

From this folder in the matching environment:

```powershell
python -B test_dlrm.py
python -B run_dlrm.py --data-dir 'C:\path\to\provided-datasets' --ctr-artifacts-dir 'C:\path\to\neural-ctr-artifacts' --artifacts-dir 'C:\path\outside\repository\dlrm-artifacts-new' --output-dir 'C:\dlrm-results-new'
```

The provided `reproduce.ps1` locates the existing workspace datasets and CTR artifacts, runs tests, and writes new timestamped result/artifact folders. It accepts path overrides. Existing directories are not overwritten. The completed CTR artifact files are required for exact split/preprocessing verification; keep them with the local project. No earlier model is rerun. A deliberate reproduction repeats the final evaluation and must not become test-driven tuning.

Audit correction: timestamped results now default to external `work/` to avoid Windows path-length failures; `-OutputDirectory` overrides the location. On a fresh checkout first reproduce CTR with an explicit `-ArtifactsDirectory`, then pass that exact directory as DLRM's `-CTRArtifactsDirectory`. Supply `-PythonPath`, `-DataDirectory`, `-ArtifactsDirectory` and short writable output paths as needed. Local default paths are conveniences, not a portable dataset distribution mechanism.

Weights, fitted preprocessing and row indices stay outside Git in `work/dlrm-artifacts`; results contain only aggregate statistics and plots. The comparison reads existing CF/CTR results without modifying them.

Five synthetic checks verify exact pairwise values and pair count, analytical versus finite-difference interaction gradients, shape/skip-path correctness, all-parameter gradient presence, deterministic initialization, matching d4 ablation starts, and fitting a tiny dataset. The complete real-data experiment is run separately. We do not use final test labels in these development tests.

## Interview checklist and limitations

- Derive the 351 pairs and explain why self-pairs and duplicates are excluded.
- Explain why the bottom output and embedding dimensions must agree.
- Trace a click label through BCE, top MLP, dot-product gradients, embedding rows and bottom MLP.
- Explain the dense skip path, sigmoid versus logit, and Adam versus simple SGD.
- Distinguish explicit feature interactions from raw concatenation and from CF's single user–item dot product.
- Discuss imbalanced labels, rare/unseen categories, single-seed uncertainty and validation threshold selection.
- Explain why CF rating RMSE cannot be directly compared with CTR classification metrics on different data.
- Recognize that these anonymized data do not establish causal, future-time or unseen-user performance.
- Recognize that a more structured architecture may still fail to outperform a simple model on this small dataset.
