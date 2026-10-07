# Mandatory Task 3 - completed engineering checks

## Status

Complete minimum implementation of Parts A, B, C and Final on the official supplied Shopee archive. No access blocker remains. No changes to other implementations, official instructions or commits were made during that historical check. This is a modest CPU baseline, not a claim of competitive leaderboard performance.

## Dataset and experiment completion

- 34,250 labeled listings; 11,014 groups; 32,412 referenced training image files, all successfully decoded. There are 1,838 repeated image-filename rows and 1,656 repeated normalized-title rows. Three public test rows/images are available.
- Training/validation/local-test rows: 20,551 / 6,894 / 6,805. Group IDs, exact image hashes and normalized titles do not cross splits. Full data is retained across these partitions.
- Three text representations, three image configurations and three multimodal configurations completed. Eight fixed validation thresholds per configuration; no test-based reselection. Explicit self-only baseline, text/image ablations, precision/recall curves, image neighbors and actual TP/FP/FN analysis are included.
- Validation-selected final: character 3-5-gram TF-IDF + 159-D HSV/spatial/DCT image descriptor, equal cosine-score fusion, equal nonempty perceptual hashes override score to one; threshold 0.60.
- Final validation matching F1: **0.777650**. Local test matching F1: **0.769215**; nonself pair precision **0.654378**, recall **0.678851**, F1 **0.666390**. Scores are on 0-1 scale.
- Extraction, representations and evaluation took about 491 seconds on this run, excluding archive extraction and final report rendering/review. A new machine's time may differ.

## Verification performed

1. Six unit tests pass: text normalization/training vocabulary, image shape/finiteness/determinism, duplicate-safe seeded splitting, hand-checkable metrics, sparse/dense blockwise similarity equivalence and threshold behavior, and fusion/hash semantics. Float32 comparisons use an appropriate numerical tolerance.
2. The actual documented reproduce.ps1 wrapper completed tests and the full experiment pipeline successfully.
3. Independently recomputed matching F1 and nonself pair precision/recall from all nine saved test-prediction lists using Python sets; all values match the CSV tables. No model inference was rerun for this check.
4. Checked that recorded thresholds maximize their corresponding validation grids with the documented tie rule.
5. All four notebooks parse as nbformat 4 JSON and all code cells compile. Result/figure outputs were populated from this actual run. Notebook implementation cells expose the shared functions; full experiments are orchestrated by src/run.py. We do not claim a separate full notebook-kernel execution.
6. Rendered and visually inspected all three final PDF pages, selected image error sheets, EDA product/challenge sheets, image-neighbor sheet and final threshold plot. No clipping or overlapping content was observed. Poppler printed font-availability notices, but the rendered report text was legible.
7. The historical hash comparison verified other task files and official recruitment files against their earlier snapshots. This statement describes that earlier check, not this publication snapshot.
8. Raw images/CSVs, feature arrays, fitted vectorizers, full match lists and split IDs remain outside Git under work/. Repository outputs contain documentation, aggregate metrics and limited illustrative thumbnails only. FILES-CREATED.txt lists this task's added files.

## Reproducibility and provenance

GUIDE.md provides the exact invocation; reproduce.ps1 accepts explicit Python/data/artifact/output locations. The complete pipeline is CPU-only, seeded at 2026, with two BLAS threads. Source and table hashes, dependency versions and fixed choices are recorded in Final/results/run_manifest.json and selection.json. The reporting code was subsequently extended with manual visual observations; report_revision.json records that documentation-only revision separately. Matching, fitting, selection and predictions were not changed. src/observations.json contains those recorded-run observations; on a different dataset they must not be treated as newly observed results.

## Remaining limitations

There is no hidden Kaggle test score. submission.csv is the format check on three public rows, not a complete historical competition submission. Image-only HSV/spatial baselines underperform self-only and select the upper threshold-grid boundary; this is disclosed rather than hidden or retuned on test. The DCT-enhanced representation performs better but is not semantically invariant. Brand/variant confusion, changed backgrounds, noisy titles and differing label granularity remain. One split/seed provides no confidence interval. Nothing further is required to reproduce this Task 3 baseline; repository publication and any other recruitment requirements remain separate work.
