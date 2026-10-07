> Historical audit. File inventory edited on October 7, 2026 to omit the withdrawn task; recorded results are unchanged.

# Mandatory Task 1 — final engineering audit

Audit date: **October 1, 2026 (Asia/Calcutta)**. Scope: Collaborative Filtering, Neural CTR and DLRM only. No commit was created and no other task was implemented.

## 1. Overall status

**Engineering: PASS after a reproduction-launcher fix. Submission: NOT YET READY as a complete recruitment submission.**

The model implementations, mathematical operations, data handling, metric calculations and selection logic passed review. All **14 existing tests** pass, and all three documented PowerShell launchers completed after repair. An independent CF reference check also passed. Reproduced CSV values, including every epoch's non-runtime values, match the original artifacts **exactly**. All **21 SVG plots** are byte-identical across runs and parse as XML. Selected epochs match minima in the recorded validation histories. All **42 original repository files** still match the setup integrity manifest.

The audit found a real Windows path-length bug: timestamped result folders nested under the task directories made filenames too long. CF failed saving `data_audit.json`; CTR failed saving `deeper_dropout_history.csv`. The DLRM launcher used the same vulnerable construction. Launchers now write rerun results to shorter external workspace `work/` paths and accept `-OutputDirectory`. Model scripts, tests, original results and hyperparameters were not changed. No additional model search was performed.

Evidence is recorded in [audit-evidence.json](audit-evidence.json). Reproduction is verified on the supplied installed runtime; installation into a brand-new environment was not tested. Durations are machine/run dependent.

Severity definitions: **CRITICAL** = must resolve before submission; **IMPORTANT** = should address or explicitly disclose; **MINOR** = optional cleanup; **OK** = no issue found within this audit.

## 2. Per-stage audit table

| Check | CF | Neural CTR | DLRM |
|---|---|---|---|
| Exact README coverage | OK: two methods, same protocol, justified dataset, experiments/results/plots | OK: vanilla architectures, required metrics, curves/calibration; DCN is optional | OK: paper notes, own implementation, dots, ablation, cost/memory, cross-stage comparison |
| Correct dataset | OK: permitted MovieLens 100K, verified official archive | OK: supplied CSVs, original hashes | OK: same CSV hashes as CTR |
| No pretrained/ready-made recommender | OK: NumPy own neighbor and MF equations | OK: own network from PyTorch primitives | OK: own bottom/embedding/interaction/top modules; no pretrained DLRM |
| Split | OK: 71,953 / 8,047 / 20,000 | OK: 32,000 / 8,000 / 10,000 stratified | OK: identical saved CTR split verified |
| Training-only fitting | OK: maps, means, similarities, learned vectors | OK: medians, transforms/scales, vocabulary/frequency cutoff | OK: same unchanged CTR helper; fitted output equality checked |
| Missing/unknown handling | OK: missing ratings never become zeros/negatives; explicit fallbacks | OK: numeric imputation + indicators, missing/rare/unseen category IDs | OK: same handling as CTR |
| Duplicates/overlap | OK: no duplicate or overlapping user-item pairs | OK: no duplicate feature rows or cross-split overlap | OK: same integrity checks and source hashes |
| Metrics | OK: RMSE/MAE and fallback counts | OK: AUC/AP/trapezoidal area/log loss/accuracy/F1/precision/recall/Brier | OK: identical metric code and conventions |
| Validation selection | OK: k and MF configuration/epoch use validation RMSE | OK: architecture/epoch by validation log loss; threshold by validation F1 | OK: dot configuration/epoch by validation log loss; threshold by validation F1 |
| Test isolation | OK: selected models only after selection | OK: one selected-model probability vector per run | OK: one selected DLRM probability vector per run; no ablation test evaluation |
| Seeds and reproducibility | OK on tested runtime: fixed NumPy generators | OK on tested runtime: fixed Python/NumPy/Torch seeds, deterministic CPU | OK: same seed and shuffling policy as CTR |
| Documented launcher runs | OK after shared path-construction defect repaired | OK after repair | OK after preventive repair of same construction |
| Tests | OK: 5/5 + independent scalar-reference audit | OK: 4/4 | OK: 5/5 + checkpoint reload validation match |
| Outputs/docs | OK: original results and 5 plots present | OK: histories, stats, metrics and 8 plots present | OK: paper/architecture/final comparison, histories and 8 plots present |
| Official files preserved | OK | OK | OK |
| Artifact exclusion | OK currently; portable task-local ignore rules added | OK: raw CSVs and weights external | OK: weights/preprocessing/indices external |
| Submission portability | IMPORTANT: explicit paths/environment needed away from this workspace | IMPORTANT: same, plus supplied CSV access | IMPORTANT: also requires generated CTR preprocessing artifacts and sibling helper/results |
| Interpretation | IMPORTANT: MF epoch cap, not convergence | IMPORTANT: single seed, imbalance, threshold optimism, overfitting | IMPORTANT: no overall improvement over CTR; ablation is not parameter-matched |

### CF details

Centered cosine uses only co-rated items in both numerator and norms. Means are each user's training-only means. The overlap count is computed with float masks (no integer overflow); minimum overlap is two. Self-similarities are removed; only positive neighbors who rated the target item are used, with k in {5,10,20}. Missing target neighbors use user/global means. An independent scalar loop reproduced 100 similarities and 120 predictions/fallback decisions.

MF uses `mu + user_bias + item_bias + dot(user_vector,item_vector)`. Its analytical gradients differentiate the stated half-MSE plus per-observation L2 objective. Batch-size division is present; `np.add.at` correctly accumulates repeated IDs; all gradients use pre-update values. Finite differences and the numerical walkthrough pass. Cold-start IDs are masked rather than indexing row -1. No test rating fits a mean, vocabulary, factor or hyperparameter.

All four MF runs select epoch 300 and were still improving. This is a documented optimization limitation, not a numerical bug or reason to alter the predeclared budget after viewing test scores. The claimed preference for neighborhoods is qualified to this run. Rating RMSE/MAE is a justified interpretation of the CF task, which does not name a metric; the parent's binary-CTR metric list is not forced onto star ratings.

### Neural CTR details

All 13 numeric and 26 categorical columns are present. Numeric medians, signed-log transformed means/std and vocabularies are training-only. The 13 missing indicators are appended consistently. Missing categories map to 0, rare/unseen to 1; integer IDs are embedding indices. Special-token rows may receive little useful signal in columns with few training missing/rare values; this is already disclosed.

Raw logits feed `BCEWithLogitsLoss`; sigmoid is applied for probability metrics, not twice during training. Adam, batching, `zero_grad`, `backward`, `step` and `eval`/no-grad evaluation are correctly used. The 3.2% class imbalance is not hidden: majority accuracy and zero F1 at threshold 0.5 are reported, alongside AP and threshold 0.11. Architecture choice is by validation log loss, and the fixed validation-F1 grid selects the threshold before test inference.

AP is the primary PR-AUC convention; the separately reported trapezoidal area can be misleading for a constant predictor. The report explains that distinction. Log-loss/BCE behavior and simple metric cases are tested. The validation set serves both model and threshold selection, so validation F1 is selection-optimistic; the unchanged final test provides the held-out estimate.

### DLRM details

There are 27 vectors (one dense and 26 categorical), giving **27×26/2 = 351** distinct off-diagonal pairs: 325 category-category and 26 dense-category interactions. `bmm` forms the Gram matrix and strict-lower-triangle indexing excludes self-pairs/duplicates. The selected dimension is 8, bottom MLP is 26→32→8, dense skip adds eight values, and top MLP is 359→64→32→1. Parameter count independently matches the recorded **232,209** (205,928 embedding parameters).

Tests verify exact pairwise values, dimensions, skip path, finite-difference interaction gradients, gradient presence and tiny-data learning. The concat ablation preserves categorical inputs and shares d4 bottom/embedding initialization; it changes top input width and is explicitly not parameter-matched. Final selection is restricted to actual dot-product DLRMs; concat is diagnostic, not silently substituted. Memory values are analytical estimates, not peak-RAM measurements. Threshold 0.07 is selected on validation; saved-weight reload matches validation exactly before final test inference.

## 3. Critical, important and minor issues

| ID | Severity | Finding / disposition |
|---|---|---|
| R1 | CRITICAL — FIXED | Documented CF/CTR reproduction failed on Windows long output paths. Same defect existed in the DLRM launcher. All three launchers repaired and executed successfully. |
| S1 | CRITICAL — OPEN, submission process | Local repository has no configured remote, tracked files or commits. Required private named GitHub repository, collaborators and submitted link are not evidenced here. No remote action or commit was authorized by this audit; verify/create these before actual submission. |
| S2 | CRITICAL for full recruitment submission, OUT OF SCOPE | Mandatory Task 1 alone is not the entire recruitment requirement. Other mandatory work and at least one elective remain separate requirements. This audit makes no claim they are complete and does not start them. |
| P1 | IMPORTANT — documented | Default launcher paths depend on this workspace. On another machine use explicit Python/data/artifact/output paths and a short checkout location. DLRM depends on sibling CTR code/results and externally generated CTR indices/preprocessing; reproduce CTR first and pass that exact artifact directory. |
| P2 | IMPORTANT — verification boundary | Reproduction passed with installed versions; no clean-environment package installation was tested. Preserve version records and validate dependency availability before moving machines. No dependency changes were needed here. |
| G1 | IMPORTANT — FIXED | Dataset exclusions previously depended on local `.git/info/exclude`, which does not travel with a clone. Added a new task-local `.gitignore` for ZIPs, weights, split arrays, caches and rerun folders; official root ignore file unchanged. |
| M1 | IMPORTANT — disclosed, not a bug | CF MF stopped at epoch cap while improving. Do not call it converged or change experiments merely to chase score. |
| M2 | IMPORTANT — disclosed, not a bug | CTR/DLRM overfit, have few positives and use one seed. Tiny architecture differences are not statistically established. Threshold-selected F1 is not a business-optimal operating policy. |
| S3 | IMPORTANT — process | Official guidance asks for incremental commits; current no-commit state follows the user's instructions. Do not fabricate historical incremental work. Plan transparent commits only when authorized. |
| S4 | IMPORTANT — candidate review | Official guidance permits AI help but advises against having AI draft an entire solution and requires understanding every submitted line. Candidate review, ownership and truthful explanation remain necessary; passing tests does not satisfy that human requirement. |
| V1 | MINOR — open | SVG XML and deterministic regeneration verified; rendered appearance was not visually inspected. Optional visual review before submission. |
| V2 | MINOR — open | Environment JSON contains local paths as provenance. Paths are not credentials, but can be reviewed for portability/privacy before sharing. |

No unresolved mathematical, leakage, metric or model-selection defect was found in the three implementations.

## 4. Fixes made and boundaries

- Modified only the three `reproduce.ps1` launchers to place timestamped results under external `work/` and accept `-OutputDirectory`; millisecond suffixes reduce accidental collisions.
- Corrected the three user-authored guides' reproduction examples to recommend short writable output paths and explain path overrides/CTR artifact chaining.
- Added task-local `.gitignore`; checked that the supplied task ZIP and weight extensions are excluded by the portable rules.
- Preserved the audit's failed partial outputs outside the checkout under `work/audit-failed-runs`; did not delete original results.
- Added this audit, machine-readable evidence and an exact commit manifest.
- **No `run_cf.py`, `run_ctr.py`, `run_dlrm.py`, test code, original recorded result, official README or original dataset changed.** Source hashes match original run environment records.

## 5. Tests, reruns and reported-result reconciliation

| Stage | Tests | Full successful rerun | Reconciliation |
|---|---:|---:|---|
| CF | 5 | ~109.4 seconds | 6 CSVs exact excluding timing; 5 SVGs byte-identical |
| CTR | 4 | ~17.6 seconds | 8 CSVs exact excluding timing; 8 SVGs byte-identical |
| DLRM | 5 | ~21.6 seconds | 8 CSVs exact excluding timing; 8 SVGs byte-identical |

Runtime comparisons are not performance benchmarks: some audit work overlapped. Initial failed reproduction attempts are documented separately and do not replace the successful runs. The additional independent CF checker passed, official hashes matched, and generated `RESULTS.md` metric rows were checked against CSV rounding. `FINAL-COMPARISON.md` metrics match source artifacts; all best-epoch claims match history minima. Review-note observations on overfitting, thresholds, confusion counts, cost and CF convergence were cross-checked against the corresponding logs/CSV files.

Key unchanged test results:

- CF neighbors: RMSE **0.972015**, MAE **0.762880**; MF: RMSE **0.997034**, MAE **0.797739**.
- Neural CTR: ROC-AUC **0.694626**, AP **0.080961**, log loss **0.138766**, threshold-0.11 F1 **0.102190**.
- DLRM: ROC-AUC **0.694625**, AP **0.075094**, log loss **0.139808**, threshold-0.07 F1 **0.118790**.

Cross-task consistency: CTR and DLRM have identical input hashes, row indices, preprocessing, seed policy, metric definitions, validation-log-loss selection and validation-F1 threshold rule. Threshold values differ by design. CF's MovieLens rating task is not numerically comparable to CTR classification; the final comparison correctly separates it.

**Test-use clarification:** this user-requested reproducibility audit necessarily reran final evaluations. “Once” applies to each complete experiment pipeline after model selection; it does not mean the test data have only ever been evaluated once across the project. No scores informed new model choices, hyperparameters or extra trials. Original results were retained.

## 6. Reproduction commands

From this existing workspace, these exact launchers were exercised after the fix (each runs its tests first):

```powershell
& './outputs/Intelligence-SIG-Recs-2026-main/mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/01_CollaborativeFiltering/reproduce.ps1'
& './outputs/Intelligence-SIG-Recs-2026-main/mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/02_NeuralCTR/reproduce.ps1'
& './outputs/Intelligence-SIG-Recs-2026-main/mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/03_DLRM/reproduce.ps1'
```

On a fresh machine use a short checkout path, obtain the same supplied CSVs externally, and provide explicit paths. For example, after setting `$python`, `$taskRoot`, `$data`, `$runRoot` to actual absolute paths in a matching environment:

```powershell
& "$taskRoot/01_CollaborativeFiltering/reproduce.ps1" -PythonPath $python -DataDirectory "$runRoot/movielens" -OutputDirectory "$runRoot/cf-results"
& "$taskRoot/02_NeuralCTR/reproduce.ps1" -PythonPath $python -DataDirectory $data -ArtifactsDirectory "$runRoot/ctr-artifacts" -OutputDirectory "$runRoot/ctr-results"
& "$taskRoot/03_DLRM/reproduce.ps1" -PythonPath $python -DataDirectory $data -CTRArtifactsDirectory "$runRoot/ctr-artifacts" -ArtifactsDirectory "$runRoot/dlrm-artifacts" -OutputDirectory "$runRoot/dlrm-results"
```

Directories must be new/empty and writable; artifacts/data must be outside the checkout. CF can fetch its verified official archive if absent (network permission required); CTR/DLRM must use the organizer-supplied dataset. The direct Python commands in each guide support non-PowerShell environments. Keep the relative sibling task layout intact for DLRM's read-only imports. Existing results and the comparison audit metadata must be included in the submission, because DLRM uses the prior CTR result hashes for its exact-comparison check.

## 7. Submission and repository risks

`git ls-files` is empty and nothing is staged or committed. Consequently there are no datasets or model artifacts in Git history. The checkout still contains the **original** organizer CTR ZIP (~4.17 MB) and another original task ZIP; these were preserved and are ignored locally. Distinguish “present in checkout” from “committed to Git.” No generated model weights, raw rating/CTR copies, split arrays or vocabularies are in the three stage folders.

Use the explicit manifest below rather than `git add .`. It excludes source archives and all external `work/` files, checkpoints, failed runs and rerun output. Original READMEs and structure must be preserved. If importing the official remote instead of this ZIP-derived checkout, preserve its existing tracked upstream files/history; do not forcibly remove upstream assets based solely on this new-file manifest. Add only this task's new deliverables on top.

A targeted credential-pattern scan of the task folders found no obvious keys/password assignments/private-key blocks. This is a bounded check, not a guarantee that every possible secret format was detected. No external GitHub privacy/collaborator verification was performed, and no submission was made.

## 8. Exact files to commit when authorized

The manifest includes the original text instructions/ignore files required to preserve this currently untracked ZIP-derived repository, plus the three completed stage deliverables and audit files. It excludes both dataset ZIPs. It is not authorization to commit now. No files in other tasks are changed or implemented; their original text instructions are included only for structure preservation.

Machine-readable equivalent: [MANDATORY-TASK-1-COMMIT-FILES.txt](MANDATORY-TASK-1-COMMIT-FILES.txt). All following paths are relative to the repository root.

Total: 120 files.

```text
.gitignore
README.md
mandatory-tasks/recommender-systems-cf-to-dlrm/.gitignore
mandatory-tasks/recommender-systems-cf-to-dlrm/MANDATORY-TASK-1-COMMIT-FILES.txt
mandatory-tasks/recommender-systems-cf-to-dlrm/MANDATORY-TASK-1-FINAL-AUDIT.md
mandatory-tasks/recommender-systems-cf-to-dlrm/README.md
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/01_CollaborativeFiltering/CF-GUIDE.md
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/01_CollaborativeFiltering/README.md
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/01_CollaborativeFiltering/REVIEW-NOTES.md
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/01_CollaborativeFiltering/reproduce.ps1
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/01_CollaborativeFiltering/requirements.txt
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/01_CollaborativeFiltering/results/RESULTS.md
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/01_CollaborativeFiltering/results/comparison.csv
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/01_CollaborativeFiltering/results/comparison.svg
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/01_CollaborativeFiltering/results/data_audit.json
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/01_CollaborativeFiltering/results/environment.json
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/01_CollaborativeFiltering/results/mf_d16_l2_0.01_history.csv
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/01_CollaborativeFiltering/results/mf_d16_l2_0.0_history.csv
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/01_CollaborativeFiltering/results/mf_d32_l2_0.01_history.csv
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/01_CollaborativeFiltering/results/mf_d8_l2_0.01_history.csv
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/01_CollaborativeFiltering/results/mf_training_loss.svg
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/01_CollaborativeFiltering/results/mf_validation.svg
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/01_CollaborativeFiltering/results/neighbors.svg
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/01_CollaborativeFiltering/results/rating_distribution.svg
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/01_CollaborativeFiltering/results/selected_configuration.json
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/01_CollaborativeFiltering/results/validation_experiments.csv
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/01_CollaborativeFiltering/run_cf.py
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/01_CollaborativeFiltering/test_cf.py
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/02_NeuralCTR/CTR-GUIDE.md
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/02_NeuralCTR/README.md
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/02_NeuralCTR/REVIEW-NOTES.md
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/02_NeuralCTR/reproduce.ps1
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/02_NeuralCTR/requirements.txt
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/02_NeuralCTR/results/RESULTS.md
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/02_NeuralCTR/results/architecture_comparison.svg
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/02_NeuralCTR/results/baseline_validation.json
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/02_NeuralCTR/results/comparison.csv
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/02_NeuralCTR/results/data_audit.json
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/02_NeuralCTR/results/deeper_dropout_history.csv
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/02_NeuralCTR/results/deeper_dropout_learning.svg
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/02_NeuralCTR/results/deeper_history.csv
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/02_NeuralCTR/results/deeper_learning.svg
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/02_NeuralCTR/results/environment.json
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/02_NeuralCTR/results/feature_statistics.csv
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/02_NeuralCTR/results/selected_configuration.json
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/02_NeuralCTR/results/small_history.csv
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/02_NeuralCTR/results/small_learning.svg
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/02_NeuralCTR/results/test_calibration.csv
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/02_NeuralCTR/results/test_precision_recall.svg
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/02_NeuralCTR/results/test_reliability.svg
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/02_NeuralCTR/results/validation_calibration.csv
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/02_NeuralCTR/results/validation_experiments.csv
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/02_NeuralCTR/results/validation_precision_recall.svg
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/02_NeuralCTR/results/validation_reliability.svg
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/02_NeuralCTR/run_ctr.py
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/02_NeuralCTR/test_ctr.py
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/03_DLRM/DLRM-GUIDE.md
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/03_DLRM/FINAL-COMPARISON.md
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/03_DLRM/PAPER-NOTES.md
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/03_DLRM/README.md
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/03_DLRM/REVIEW-NOTES.md
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/03_DLRM/reproduce.ps1
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/03_DLRM/requirements.txt
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/03_DLRM/results/RESULTS.md
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/03_DLRM/results/ablation.svg
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/03_DLRM/results/comparison.csv
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/03_DLRM/results/concat_d4_ablation_history.csv
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/03_DLRM/results/concat_d4_ablation_learning.svg
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/03_DLRM/results/ctr_vs_dlrm.csv
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/03_DLRM/results/data_audit.json
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/03_DLRM/results/dot_d4_history.csv
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/03_DLRM/results/dot_d4_learning.svg
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/03_DLRM/results/dot_d8_history.csv
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/03_DLRM/results/dot_d8_learning.svg
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/03_DLRM/results/environment.json
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/03_DLRM/results/selected_configuration.json
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/03_DLRM/results/test_calibration.csv
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/03_DLRM/results/test_precision_recall.svg
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/03_DLRM/results/test_reliability.svg
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/03_DLRM/results/validation_calibration.csv
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/03_DLRM/results/validation_experiments.csv
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/03_DLRM/results/validation_precision_recall.svg
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/03_DLRM/results/validation_reliability.svg
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/03_DLRM/run_dlrm.py
mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/03_DLRM/test_dlrm.py
mandatory-tasks/recommender-systems-cf-to-dlrm/audit-evidence.json
mandatory-tasks/recommender-systems-cf-to-dlrm/datasets/README.md
mandatory-tasks/shopee-product-matching/Final/readme.md
mandatory-tasks/shopee-product-matching/Part_A/readme.md
mandatory-tasks/shopee-product-matching/Part_B/readme.md
mandatory-tasks/shopee-product-matching/Part_C/readme.md
mandatory-tasks/shopee-product-matching/readme.md
non-mandatory-tasks/causal-inference/README.md
non-mandatory-tasks/cross-lingual-summarization/FINALE/README.md
non-mandatory-tasks/cross-lingual-summarization/PARTA/README.md
non-mandatory-tasks/cross-lingual-summarization/PARTB/README.md
non-mandatory-tasks/cross-lingual-summarization/PARTC/README.md
non-mandatory-tasks/cross-lingual-summarization/README.md
non-mandatory-tasks/crossmodal-alignment/README.md
non-mandatory-tasks/fourier-neural-operator-field-unmixing/README.md
non-mandatory-tasks/graphrag-rl-retrieval/README.md
non-mandatory-tasks/machine-unlearning-backdoor-removal/README.md
non-mandatory-tasks/ml-for-code-parallelization/README.md
non-mandatory-tasks/multi-agent-news-pipeline/FINALE/README.md
non-mandatory-tasks/multi-agent-news-pipeline/PARTA/README.md
non-mandatory-tasks/multi-agent-news-pipeline/PARTB/README.md
non-mandatory-tasks/multi-agent-news-pipeline/PARTC/README.md
non-mandatory-tasks/multi-agent-news-pipeline/README.md
non-mandatory-tasks/neural-odes/README.md
non-mandatory-tasks/quantvision-quantization-segmentation/.gitignore
non-mandatory-tasks/quantvision-quantization-segmentation/README.md
non-mandatory-tasks/raindrop-removal/FINALE/README.md
non-mandatory-tasks/raindrop-removal/PARTA/README.md
non-mandatory-tasks/raindrop-removal/PARTB/README.md
non-mandatory-tasks/raindrop-removal/PARTC/README.md
non-mandatory-tasks/raindrop-removal/README.md
```
