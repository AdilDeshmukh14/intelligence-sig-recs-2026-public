# Neural CTR first-run review

## Selected model and outcome

Validation log loss selected **small**, restored to **epoch 3**: 26 separate 4-dimensional categorical embeddings, 26 processed numeric/missing inputs, concatenation to 130 values, `Linear(130,32) -> ReLU -> Linear(32,1)`, then sigmoid for probabilities. There are **107,189 trainable parameters**, mostly in embeddings. No dropout is used by the selected model. Adam uses learning rate 0.001 and weight decay 0.00001, with batch size 512, seed 2026, a 25-epoch maximum and patience 4.

The selected model's only test prediction pass occurred after architecture/epoch and threshold selection. All metric rows and figures use the same resulting probabilities.

| Metric | Validation (8,000) | Test (10,000) |
|---|---:|---:|
| ROC-AUC | 0.723155 | 0.694626 |
| PR-AUC, average precision | 0.081349 | 0.080961 |
| PR-AUC, trapezoidal | 0.080088 | 0.079531 |
| Log loss | 0.131717 | 0.138766 |
| Brier score | 0.030296 | 0.031768 |
| Accuracy, threshold 0.5 | 0.968000 | 0.966500 |
| F1, threshold 0.5 | 0 | 0 |
| Accuracy, selected threshold 0.11 | 0.940250 | 0.938500 |
| F1, selected threshold 0.11 | 0.146429 | 0.102190 |
| Precision, threshold 0.11 | 0.134868 | 0.100000 |
| Recall, threshold 0.11 | 0.160156 | 0.104478 |

At threshold 0.5 the model predicts no clicks, so accuracy equals the majority-class baseline. The threshold 0.11 maximizes validation F1 on the predetermined grid. Test precision/recall are modest: **35 true-positive clicks, 315 false positives and 300 missed clicks**. This is a useful first probability baseline, not a high-performing click detector or production deployment recommendation.

The constant training-prevalence baseline has test ROC-AUC **0.5**, AP **0.0335**, log loss **0.146741** and accuracy **0.9665**. The neural model improves ranking and log loss; the threshold change sacrifices accuracy to detect some positive cases. For the constant predictor, trapezoidal PR-AUC is approximately 0.517 because of interpolation between the conventional endpoints; this is not meaningful evidence of good ranking. AP is our primary reported PR area and correctly matches prevalence for constant scores.

## Architecture experiments and overfitting

| Trial | Hidden layers | Dropout | Best epoch / stopped epoch | Validation log loss | Validation ROC-AUC | Validation AP | Training seconds |
|---|---|---:|---|---:|---:|---:|---:|
| small | 32 | 0 | 3 / 7 | 0.131717 | 0.723155 | 0.081349 | 4.09 |
| deeper | 64,32 | 0 | 2 / 6 | 0.132261 | 0.719382 | 0.076794 | 3.30 |
| deeper_dropout | 64,32 | 0.2 | 2 / 6 | 0.132495 | 0.719469 | 0.075985 | 3.62 |

All trials overfit with continued training. For small, training log loss falls from **0.12222 at the selected epoch** to **0.05976** at epoch 7, while validation loss rises from **0.13172** to **0.18616**. The deeper model ends with training/validation losses **0.05572 / 0.19858**. Dropout reduces that late deterioration somewhat (**0.05982 / 0.18800**) but does not improve its best validation loss. Early stopping and restoring the best weights matter more here than adding model capacity.

These differences come from one seed and 256 validation clicks. They do not prove the smallest architecture is universally superior or establish statistical significance. We did not add more trials after looking at test results.

## Data and calibration observations

Training/validation/test sizes are **32,000 / 8,000 / 10,000**. Source training is 3.2% positive; test contains 335 clicks (3.35%), reported only after final evaluation. There are no duplicate feature rows, duplicate full rows, or cross-split feature overlaps. Raw source files match their recorded SHA256 hashes after the run.

Many numerical entries are missing and several categorical fields have thousands of distinct values, explaining why train-only imputation and rare/unseen handling matter. Full per-feature statistics are in `results/feature_statistics.csv`; unknown categories cannot acquire a unique representation from held-out data.

The ten equal-count test calibration bins contain 1,000 rows each. The highest bin averages probability **0.1072** with observed click fraction **0.095**; some lower bins underpredict observed clicks. This is imperfect calibration with limited positive counts, not a calibrated-probability guarantee. Reliability plots are descriptive: no parameters or threshold were changed using them.

## Verification and reproducibility

The entire pipeline completed in approximately **16.6 seconds** on CPU (two PyTorch threads; Windows 11, AMD64 Family 25 Model 80, 12 logical CPUs). The environment and input hashes are recorded under `results/`. Existing runtime packages sufficed; no shared dependency was changed. No existing CF file or official repository file changed, and no commits were made.

Four synthetic tests pass: preprocessing/leakage and unknown handling; tensor shapes, gradients and deterministic initialization/evaluation; fitting a tiny separable dataset; metrics and threshold choice with known answers. SVG plots pass XML structure validation; they were not visually rendered during this run. The reproduction script passes syntax validation, and the underlying complete Python pipeline was executed successfully.

Use `reproduce.ps1` to rerun tests and all experiments into fresh timestamped output and external artifact folders. The selected checkpoint, fitted vocabulary/statistics and split indices are external to Git under `work/neural-ctr-artifacts`. Do not use reruns to tune against the final test outcomes.

## Decisions and limitations

- Median imputation, signed-log scaling and standardization are fit only on training. Missing indicators add 13 inputs.
- A frequency cutoff of two groups singleton/unseen categories and reduces model size, but loses rare-category distinctions.
- Architecture selection uses validation log loss, not accuracy; F1 selects a separate threshold.
- Unweighted BCE preserves the observed label distribution; no oversampling or class weighting is used.
- No semantic time/group fields are documented, so this random holdout cannot establish future or unseen-user performance.
- The optional Deep & Cross Network bonus is not implemented; neither is DLRM. There are no unresolved execution failures.

Before the interview, explain why an always-negative classifier has high accuracy, how embeddings and missing indicators enter the network, why BCE uses logits during training, what `backward()` and Adam update, how dropout differs between training and evaluation, and why validation chooses both the checkpoint and operating threshold before test evaluation.
