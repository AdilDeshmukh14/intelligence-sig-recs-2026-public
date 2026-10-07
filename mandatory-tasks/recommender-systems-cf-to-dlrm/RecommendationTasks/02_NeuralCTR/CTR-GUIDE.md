# Neural click-through-rate prediction

## Scope and requirements

This stage predicts the probability that an advertising impression receives a click. It uses the supplied `dataset (tasks 2 and 3).zip`, not MovieLens or another substitute. The implementation covers only Neural CTR. Collaborative Filtering is preserved, DLRM is not implemented, and the optional Deep & Cross Network bonus is not attempted.

The local task README requires a vanilla network consuming encoded categorical and numeric features, several small architectures, validation-based selection, ROC-AUC, accuracy, PR-AUC, log loss, a justified threshold metric, training/validation curves, and overfitting investigation. It suggests a calibration/reliability plot where possible. All are included. The README does **not** prescribe embedding size, hidden widths, validation fraction, optimizer, or epoch count; those are explicit choices below. No pretrained weights or end-to-end recommendation package is used. PyTorch provides only ordinary layers, automatic differentiation and Adam; scikit-learn supplies splitting and metrics, not the model.

## Data and preparation

The provided CSVs contain 40,000 training and 10,000 test impressions. One row is one impression; `label=1` denotes a click and `label=0` a non-click. The source training file contains 1,280 clicks (3.2%). There are no documented real-world feature meanings beyond the supplied anonymized column names: we do not invent user IDs, timestamps or campaign interpretations.

- Target: `label`.
- Numerical features: `integer_feature_1` through `integer_feature_13` (all 13 columns individually enumerated in `run_ctr.py` and `results/feature_statistics.csv`). Values are stored as decimal representations of integers; missing entries and negative values occur.
- Categorical features: `categorical_feature_1` through `categorical_feature_26` (all 26 listed in the same statistics file). These opaque strings remain categorical, even when they resemble numbers.

Use a stratified 80/20 split of the supplied **training file**, seed **2026**: 32,000 training and 8,000 validation rows, with 1,024 and 256 clicks respectively. The 10,000-row original test file remains byte-for-byte untouched. There is no prescribed validation split in the README. Random row splitting is appropriate for this first baseline because no time/group semantics are supplied; it does not prove time-forward generalization.

Input checks verify exact columns, binary nonmissing targets and finite integer-valued nonmissing numerical entries. The script checks full-row duplicates, feature duplicates and feature overlap across every pair of splits. It aborts if duplicates/overlap would require a different grouping protocol. For these files there are no duplicates or overlaps. Feature-hash overlap inspection is an integrity check, not use of test labels for selection.

### Numerical preprocessing

1. Fit per-column medians on training only; use zero if a whole training column is missing.
2. Impute missing entries with those medians.
3. Apply `sign(x) * log1p(abs(x))` to reduce skew while preserving negative values.
4. Standardize using training transformed means and standard deviations. Constant columns use a scale of one.
5. Append 13 missing-value indicators, giving **26 numerical inputs**.

### Categorical preprocessing

Fit a separate vocabulary for each field on training only. Values appearing at least twice receive their own index. Index **0** means missing; index **1** groups rare and unseen categories. Pooling singleton training values provides examples for the rare/unseen representation and limits memorization. In fields without rare or missing training values, the corresponding special vector may remain effectively untrained; this is a limitation, not hidden access to held-out data. No label encoding uses the target, and no full-dataset vocabulary is built.

`results/feature_statistics.csv` contains every feature's missing counts, training cardinality, numerical distributions, and held-out rare/unseen counts. `results/data_audit.json` records source hashes, duplicate checks, split sizes and encoded cardinalities. Saved split indices and fitted preprocessing live outside Git with the weights.

## Baseline and model

The simple sanity baseline predicts the training click rate for every row. It is evaluated on validation before neural training and on test only after selection. Its 0.5-threshold predictions are all non-clicks. This baseline illustrates why high accuracy alone is misleading for a 3.2% positive rate. The README does not require a separate logistic-regression baseline; none is claimed here.

Each neural network contains:

1. **26 separate learned embedding tables**, each producing a 4-dimensional vector.
2. Concatenation of 104 embedding values and 26 numeric/missing-indicator values: **130 inputs**.
3. Ordinary fully connected layers with ReLU and optional dropout.
4. A single linear output producing a logit `z`.
5. At inference, probability `p = sigmoid(z)`.

The output bias starts at the log-odds of training prevalence; other weights are randomly initialized. This is a training-derived intercept initialization, not pretrained knowledge. No explicit pairwise interaction layer, cross network, DLRM component, hidden pretrained model or framework recommender is present.

Predeclared experiments:

| Name | Hidden layers | Dropout after each ReLU | Purpose |
|---|---|---:|---|
| small | 32 | 0 | Lowest-capacity vanilla baseline |
| deeper | 64, 32 | 0 | Investigate a larger, deeper network |
| deeper_dropout | 64, 32 | 0.2 | Isolate dropout at the same hidden widths |

All trials share preprocessing, split, embedding dimension, seeds, optimizer, batch size and epoch budget. The larger network changes both width and depth, so this is an architecture comparison rather than an isolated depth ablation. The dropout comparison starts from the same parameter initialization; stochastic masks necessarily change its training trajectory. No test-driven additional experiments are performed.

## Training and selection

The loss is unweighted binary cross entropy, computed stably from logits using `BCEWithLogitsLoss`:

`L = -mean(y*log(sigmoid(z)) + (1-y)*log(1-sigmoid(z)))`.

We do not rebalance classes or use a positive-class weight: those choices change the effective training distribution and can distort raw click probabilities. Instead, the separate validation-selected classification threshold addresses the precision/recall tradeoff. Probability quality is assessed directly through log loss and reliability plots.

Training uses **Adam**, learning rate **0.001**, L2 weight decay **0.00001**, batch size **512**, maximum **25 epochs**, and early-stopping patience **4**. Adam adapts step sizes across sparse categorical and dense numerical parameters; it costs additional optimizer state compared with SGD. Fixed seeds are set for Python, NumPy and PyTorch. Computation uses CPU with two PyTorch threads and deterministic algorithms.

For each batch: clear gradients; look up embeddings and concatenate features; compute logits; compare with binary labels using BCE; call `backward()` to propagate gradients; then call `optimizer.step()` to update parameters. Gradients flow into embedding tables, hidden layers and output parameters. The integer category IDs are indices, not differentiable inputs. Validation uses `eval()` and no gradients, disabling dropout.

After every epoch, record online training BCE, full-training evaluation-mode log loss, validation log loss/ROC-AUC, and elapsed time. Early stopping and architecture selection use the **lowest validation log loss**. Restore that epoch's weights. Log loss is chosen because the task predicts click probabilities; it penalizes confident mistakes and avoids choosing a model from misleading imbalanced accuracy.

After selecting the architecture, choose a threshold from **0.01 to 0.99 in steps of 0.01**, maximizing validation F1, breaking ties toward the lowest threshold. F1 balances precision and recall without giving true negatives dominant influence. This is a demonstrative operating point, not a business-optimal threshold. Selection details are persisted before any test inference. The final model generates test probabilities **once**; all test metrics and plots reuse that vector. There is no train+validation refit.

## Metrics, plots and interpretation

Report ROC-AUC, accuracy, log loss, F1, precision and recall, at both 0.5 and the fixed validation-F1 threshold. The primary PR-AUC convention is **average precision (AP)**; trapezoidal PR-AUC is recorded separately to avoid ambiguity. The methods differ especially with tied or constant scores. Also record Brier score and number of evaluated rows.

Equal-count reliability plots compare average predicted click probability to observed click fraction in ten bins. These are diagnostics, not fitted calibration corrections. Precision-recall plots show the prevalence reference. Training/validation loss plots expose overfitting; architecture comparisons use only validation outcomes. The test plot does not influence further tuning.

See [results/RESULTS.md](results/RESULTS.md) for all results and plots, and [REVIEW-NOTES.md](REVIEW-NOTES.md) for observations from this run. Histories/configurations remain in CSV/JSON. SVG plots require no additional plotting dependency.

## Reproduction and artifacts

The original archive and CSVs remain outside Git in the workspace's `work/provided-datasets` directory. Fitted vocabularies/statistics, row indices and `selected_weights.pt` are in `work/neural-ctr-artifacts`. Only reproducible code, aggregate results and reports belong in the submission folder. No per-row data or predictions are copied into Git.

Tested with Python 3.12.14, NumPy 2.3.5, pandas 3.0.1, scikit-learn 1.9.0 and PyTorch 2.14.0+cpu. Exact CPU/platform, threads, runtime, command arguments and script hash appear in `results/environment.json`. The supplied runtime already has these packages; no package installation or shared-dependency change was needed.

From this folder, with a matching Python environment:

```powershell
python -B test_ctr.py
python -B run_ctr.py --data-dir 'C:\path\to\provided-datasets' --artifacts-dir 'C:\path\outside\repository\ctr-artifacts-new' --output-dir 'C:\ctr-results-new'
```

Alternatively, `reproduce.ps1` locates this machine's bundled Python, runs tests and creates timestamped output/artifact directories. It accepts `-PythonPath`, `-DataDirectory` and `-ArtifactsDirectory` overrides. Existing results are never overwritten. Running reproduction recomputes a final test score; it must not be used for test-driven tuning. No DLRM or CF pipeline is invoked.

Audit correction: timestamped outputs now default to the external workspace `work/` folder to avoid Windows path-length failures. `-OutputDirectory` overrides that location. On another machine, supply explicit short writable data/artifact/output paths and a matching Python environment; the example above is illustrative. Pass the newly generated artifact directory to DLRM's `-CTRArtifactsDirectory` rather than assuming a timestamped folder is discovered automatically.

Four synthetic tests cover train-only preprocessing/unseen and missing categories, shapes and gradient flow, deterministic initialization/evaluation, learning a tiny separable dataset, and metrics/thresholds with known answers. The complete real-data pipeline is also run.

## Limitations and interview concepts

- Features are anonymized; we cannot claim time-based, user-grouped or causal generalization.
- High-cardinality categories and few positives can cause memorization; unseen/rare values are pooled.
- One seed and a small validation positive count limit confidence in tiny architecture differences.
- The threshold is optimized on the same validation set used for model selection, so its validation F1 is optimistic. It is frozen for test.
- Calibration bins contain few clicks and have sampling uncertainty; there is no claim of perfect calibration or post-hoc recalibration.
- Accuracy alone rewards always predicting no click. Explain ROC-AUC versus AP versus log loss, and why changing a threshold does not change those probability/ranking metrics.
- Explain how concatenated embeddings differ from the CF user-item dot product, and why this vanilla MLP is not DLRM.
- Be able to trace forward pass, BCE, chain-rule gradients and Adam's update, including why dropout is disabled for evaluation.
