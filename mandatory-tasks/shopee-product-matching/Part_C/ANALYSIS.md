Baseline: 48-D HSV histogram (three 16-bin channels). Experiment 1 adds normalized 4x4 RGB spatial means (96-D total); experiment 2 adds 63 non-DC low-frequency grayscale DCT coefficients (159-D total). Each block is unit-normalized, concatenated and normalized again. Cosine compares embeddings; validation selects thresholds. Hypotheses: spatial layout and coarse shape help disambiguate similar colors. No pretrained network or learned image weights are used; the README permits another reasonable image representation. This is cheap but sensitive to background, crop, lighting and packaging and has no semantic invariance. Top-K neighbor sheets explicitly compare labels.

| model | split | threshold | matching_f1 | pair_precision | pair_recall |
|---|---|---|---|---|---|
| color | validation | 0.9500 | 0.2850 | 0.0029 | 0.3799 |
| color | test | 0.9500 | 0.2975 | 0.0028 | 0.3930 |
| spatial | validation | 0.9500 | 0.2332 | 0.0024 | 0.4319 |
| spatial | test | 0.9500 | 0.2444 | 0.0024 | 0.4520 |
| appearance | validation | 0.9500 | 0.5835 | 0.3393 | 0.2277 |
| appearance | test | 0.9500 | 0.5823 | 0.3339 | 0.2357 |
| self_only | validation | nan | 0.4575 | 0.0000 | 0.0000 |
| self_only | test | nan | 0.4653 | 0.0000 | 0.0000 |

Observation: validation favors **appearance**, matching F1 0.5835. All listed test configurations were frozen before evaluation. Differences on test are descriptive comparisons, not grounds for reselection. Threshold sensitivity and image/title examples accompany this table.

## Recorded-run observations and visual review

Observed experiments: validation matching F1 is 0.2850 for HSV, 0.2332 after spatial RGB, and 0.5835 after adding DCT shape information. Thus the spatial-layout hypothesis alone is not supported; DCT is useful in this comparison. HSV/spatial are worse than self-only (0.4575), exposing severe overmatching rather than a successful baseline. All three image thresholds selected the grid ceiling 0.95; we disclose this limited grid and do not extend it after test inspection. Positive control: two watch collages score 0.9991 despite different wording. False positive: Nescafe versus baby powder scores 0.9657; both are centrally placed bottles on large white backgrounds with bottom caption strips, although their identities are unrelated. False negative: two true Nescafe listings score 0.8176, below 0.95; package design, scale and promotional overlays differ. The tape query's neighbors include the correct tape but also a red book, while an eyeglass query retrieves unrelated objects on white backgrounds. Coarse color/layout resemblance is not semantic identity. A validated foreground-aware or frozen semantic visual encoder is a future remedy, not part of this run.

Metric: macro per-listing 2|prediction intersection truth|/(|prediction|+|truth|), including self. Pair precision/recall exclude self and count directed pairs. Scores are on 0-1 scale. Full held-out gallery retrieval, no negative subsampling or top-K cap. See ../GUIDE.md for leakage controls, resource use and reproduction.
