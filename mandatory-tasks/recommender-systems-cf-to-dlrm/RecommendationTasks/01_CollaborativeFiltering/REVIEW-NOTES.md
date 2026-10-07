# First-run review notes

## Outcome

Both required methods are implemented and the full pipeline completed in approximately **103 seconds**, on CPU using Python **3.12.14** and NumPy **2.3.5**. Hardware reported 12 logical CPUs, AMD64 Family 25 Model 80, Windows 11. Exact environment details are in `results/environment.json`.

| Selected method | Validation RMSE | Validation MAE | Test RMSE | Test MAE |
|---|---:|---:|---:|---:|
| Global training mean | 1.115805 | 0.935792 | 1.153689 | 0.968262 |
| User neighbors, k=20 | 0.942705 | 0.740109 | 0.972015 | 0.762880 |
| MF, dimension=8, L2=0.01 | 0.970272 | 0.774620 | 0.997034 | 0.797739 |

Validation contains 8,047 examples; test contains all 20,000 official test examples. Neither method discards cold-start rows. Neighborhood fallback occurs for **39/8,047 validation rows (0.485%)** and **66/20,000 test rows (0.330%)**. There are no unseen users; 23 validation rows and 38 test rows refer to items absent from training. Additional neighborhood fallbacks arise when no positive eligible neighbor is available.

The training set has 943 users, 1,628 items, and 71,953 observed ratings, approximately 4.69% density over its mapped matrix. Training ratings skew toward high scores; 4 stars is most common. There are no missing values, duplicate pairs, invalid ratings, or cross-split pair overlaps.

## Experiments and interpretation

- Neighborhood validation RMSE improves from **1.00310** at k=5, to **0.96327** at k=10, to **0.94271** at k=20. We select 20 within the requested limit; we do not increase the limit after seeing results.
- MF validation RMSE is **0.97059 / 0.97027 / 0.97073** for 16 / 8 / 32 dimensions at L2=0.01. Eight dimensions wins narrowly, not decisively. The larger representation does not justify its additional runtime in this run.
- At 16 dimensions, no regularization achieves **0.97044**, versus **0.97059** with L2=0.01. The difference is very small and does not establish a general advantage for either setting. The regularized 8-dimensional model is still the validation winner.
- MF trial runtimes are about **22.74 / 15.11 / 37.57 / 24.97 seconds** for the four listed configurations. Neighborhood fit plus validation prediction takes about **0.45 seconds** per configuration; the shared fit cost is included in each reported configuration runtime, rather than independently refitted.
- All MF configurations select epoch **300**, the predeclared cap. Validation RMSE was still decreasing: early stopping was configured but did not trigger. These results are **budget-limited, not demonstrated convergence**. No post-test extension of training was performed.
- Under this protocol, neighborhood CF has lower prediction error than this MF implementation. MF has much faster vectorized prediction: approximately 0.003 seconds for the test set versus 0.48 seconds for neighbors on this run. Those are small, machine-dependent measurements, not a production benchmark.

Use neighborhood CF when interpretable local comparisons and strong performance at this scale matter. MF provides compact representations and efficient scoring, but this first training budget does not establish its best possible accuracy. Neither result proves which architecture would win with a different optimizer, more training, different splits, or a ranking objective.

## Verification and issues

Five synthetic mathematical tests pass, including finite-difference gradient checks with regularization and repeated IDs. The complete real-data pipeline ran successfully. All 42 original repository files match the setup integrity manifest; no official README changed. No Neural CTR or DLRM work was performed and nothing was committed.

Initial setup encountered a blocked network socket; the authorized official download succeeded through the approved network execution path. A syntax error was caught and corrected before running any experiment. Matplotlib was absent, so the implementation uses dependency-free SVG plots rather than adding a plotting dependency. SVG files are structurally checked; browser visual inspection was unavailable because the browser tool blocks local file URLs. No browser-policy workaround was attempted.

## Decisions to review before further work

1. Explicit-rating RMSE/MAE, rather than converting ratings into binary CTR targets.
2. Centered cosine computed on co-rated items, minimum overlap two, positive neighbors only, no similarity shrinkage.
3. Unclipped predictions and inclusion of every cold-start evaluation row with documented fallbacks.
4. Per-observation L2 penalties on factors and biases, fixed learning rate, and the 300-epoch cap.
5. Validation selected eight dimensions although the initial model had sixteen; tiny differences are not statistically conclusive.
6. Single seed, no refit on train+validation, and no serialized checkpoint; rerun the deterministic script to reconstruct the model.

Any later investigation must preserve the distinction between validation-based decisions and final test reporting. The final test results have now been viewed; do not repeatedly optimize against them.

## What I need to understand before the interview

Read `CF-GUIDE.md`, then explain the two prediction equations without looking them up. Trace `batch_loss_and_gradients` and `sgd_update` using the numerical example. Explain why repeated IDs need accumulated gradients, why missing ratings are not negatives, why validation chooses the configuration, and why an unseen movie cannot have a learned embedding. Be able to defend the regularization convention, the limitation of two-item overlap, and the distinction between this capped run and convergence. Finally, explain honestly why our simpler neighborhood method currently wins on error while MF scores pairs faster.
