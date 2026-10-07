# DLRM first-run review

## Outcome

Selected **dot_d8 at epoch 2**, using validation log loss. The final model contains **232,209 trainable parameters** including **205,928 embedding parameters**. Architecture: bottom `26 -> 32 -> 8` with ReLUs; 26 separate 8-dimensional embedding tables; 351 unique pairwise dot products among the 27 vectors; concatenate the 8-dimensional dense output to obtain 359 inputs; top `359 -> 64 -> 32 -> 1`, ReLUs between hidden layers and sigmoid for probabilities.

The validation-F1 threshold is **0.07**, selected before final test inference. A threshold of 0.5 is also reported for transparency.

| Metric | Validation (8,000) | Test (10,000) |
|---|---:|---:|
| ROC-AUC | 0.716709 | 0.694625 |
| PR-AUC, average precision | 0.080053 | 0.075094 |
| PR-AUC, trapezoidal | 0.078403 | 0.073991 |
| Log loss | 0.133076 | 0.139808 |
| Brier score | 0.030359 | 0.031867 |
| Accuracy at 0.07 | 0.920000 | 0.918400 |
| F1 at 0.07 | 0.137466 | 0.118790 |
| Precision at 0.07 | 0.104938 | 0.093063 |
| Recall at 0.07 | 0.199219 | 0.164179 |
| Accuracy at 0.5 | 0.968000 | 0.966500 |
| F1 / precision / recall at 0.5 | 0 / 0 / 0 | 0 / 0 / 0 |

At the chosen threshold the test confusion counts are **55 true positives, 536 false positives, 280 false negatives and 9,129 true negatives**. This remains a modest click detector. Accuracy at 0.5 is high only because all predictions are non-clicks.

## Experiments and observations

| Experiment | Validation log loss | Validation AP | Parameters | Training seconds | Selected/stopped epoch |
|---|---:|---:|---:|---:|---|
| Dot interactions, d=4 | 0.133628 | 0.069836 | 128,857 | 4.12 | 2 / 6 |
| Dot interactions, d=8 | 0.133076 | 0.080053 | 232,209 | 4.53 | 2 / 6 |
| Concatenation ablation, d=4 | 0.133220 | 0.076864 | 113,049 | 2.88 | 2 / 6 |

Doubling the dimension improves validation loss and AP within the dot-product models, while increasing embedding memory. At dimension 4, the concatenation ablation actually outperforms explicit dots in this run. Its input layer is smaller and parameter count differs, so this is not a parameter-matched proof about interactions. The evidence does **not** support claiming that explicit dot products automatically improve this dataset. The ablation is diagnostic; the required final DLRM was selected from the dot-product candidates as declared before training.

All models overfit. For the selected d8 architecture, training log loss falls from **0.12657** at epoch 2 to **0.03159** at epoch 6 while validation loss rises from **0.13308** to **0.23451**. Early stopping restores epoch 2. There was no further search after viewing test metrics.

Compared with recorded Neural CTR scores, test ROC-AUC is effectively identical (~0.69463). DLRM has worse AP (**0.07509 vs 0.08096**) and log loss (**0.13981 vs 0.13877**). It obtains higher thresholded F1 (**0.11879 vs 0.10219**) and recall, but lower precision and accuracy. Thresholds differ because each was selected on validation using the same policy. These operating-point results do not establish an overall probability-quality gain.

## Cost and memory

The entire DLRM pipeline took **14.4 seconds**, including three trials, preprocessing, metrics and artifact generation. The selected d8 trial took **4.53 seconds** through six epochs. The selected model scored 10,000 test rows in about **0.032 seconds** on this run. Hardware/software: Windows 11, AMD64 Family 25 Model 80, 12 logical CPUs, CPU float32, two PyTorch threads; Python 3.12.14, NumPy 2.3.5, pandas 3.0.1, scikit-learn 1.9.0, PyTorch 2.14.0+cpu.

Selected model float32 weights occupy **928,836 bytes (~0.886 MiB)**. Weights + gradients + two Adam moments are approximately **3,715,344 bytes (~3.54 MiB)** before activations, checkpoint copies, framework overhead and other live tensors. A full 512-example Gram tensor adds **1,492,992 bytes (~1.42 MiB)**. These are calculated tensor-storage estimates, not measured peak process RAM. Saved embedding/vocabulary artifacts remain outside Git.

The selected Neural CTR network had 107,189 parameters and about 4.09 seconds of trial training over seven epochs. The DLRM has about 2.17 times as many parameters. Trial timings have different stopping epochs and are small single-run CPU measurements, not a controlled throughput benchmark.

## Calibration and limitations

Most equal-count test reliability bins underpredict clicks: the highest-probability bin averages **0.0831 predicted vs 0.093 observed**. The bottom bin slightly overpredicts (0.00886 vs 0.005). No recalibration or threshold adjustment used the test outcomes. Bin noise is substantial with only 335 test clicks.

Only one seed and a small hyperparameter budget are used. High-cardinality categories with sparse positives encourage memorization. Unseen/singleton categories share a fallback representation. Random splits of anonymous features do not establish future-time or unseen-user performance. The validation set is reused for architecture and threshold selection, so its thresholded F1 has selection optimism. There is no claim of reproducing the paper's scale or performance.

## Verification and artifact status

- Five synthetic tests passed: exact dot products and pair count, interaction gradcheck, shapes/dense skip/gradient flow, deterministic and shared ablation initialization, and learning a tiny dataset.
- The real-data pipeline ran successfully; data hashes, split indices and fitted preprocessing match Neural CTR exactly.
- Saved DLRM weights were reloaded and reproduced validation predictions exactly **before** final test inference.
- One DLRM test probability vector was generated. Unselected configurations received no test evaluation; prior CF/CTR models were not rerun.
- Existing CF/CTR file hashes and all 42 official repository files are unchanged. Nothing was committed, and no other recruitment task was implemented.
- SVG plots passed XML structure checks; no visual rendering inspection was performed. The reproduction script passed syntax validation, and its underlying full Python command was executed.

There are no unresolved execution failures. Keep the existing external CTR artifacts available because exact-comparison verification depends on them. New weights/preprocessing/split indices are in `work/dlrm-artifacts`; the reproduction script writes fresh folders.
