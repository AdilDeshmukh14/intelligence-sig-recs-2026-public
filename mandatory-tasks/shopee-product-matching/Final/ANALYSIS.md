Baseline: equally weighted cosine scores from the validation-selected text and image representations. Experiment 1 changes only text weight from 0.5 to 0.75. Experiment 2 instead keeps equal weighting and overrides the score to 1 for equal nonempty supplied image_phash values. Thresholds are retuned only on validation for each configuration. Hypotheses: stronger text weighting reduces visual false positives; hash equality recovers duplicate views but may add cross-product collisions. Text-only/image-only/equal-fusion/hash-fusion rows form the component ablation. No transitive clustering or test-based tuning is applied.

| model | split | threshold | matching_f1 | pair_precision | pair_recall |
|---|---|---|---|---|---|
| character | validation | 0.5000 | 0.7622 | 0.7610 | 0.6490 |
| character | test | 0.5000 | 0.7468 | 0.6007 | 0.6802 |
| appearance | validation | 0.9500 | 0.5835 | 0.3393 | 0.2277 |
| appearance | test | 0.9500 | 0.5823 | 0.3339 | 0.2357 |
| fusion_equal | validation | 0.6000 | 0.7739 | 0.7631 | 0.6136 |
| fusion_equal | test | 0.6000 | 0.7652 | 0.6526 | 0.6722 |
| fusion_text75 | validation | 0.5000 | 0.7694 | 0.6978 | 0.7262 |
| fusion_text75 | test | 0.5000 | 0.7529 | 0.5635 | 0.7631 |
| fusion_hash | validation | 0.6000 | 0.7777 | 0.7648 | 0.6201 |
| fusion_hash | test | 0.6000 | 0.7692 | 0.6544 | 0.6789 |
| self_only | validation | nan | 0.4575 | 0.0000 | 0.0000 |
| self_only | test | nan | 0.4653 | 0.0000 | 0.0000 |

Observation: validation favors **fusion_hash**, matching F1 0.7777. All listed test configurations were frozen before evaluation. Differences on test are descriptive comparisons, not grounds for reselection. Threshold sensitivity and image/title examples accompany this table.

## Recorded-run observations and visual review

Visually reviewed final failures: 3M VHB tape versus JOYKO tape is a false match (score 0.6961, threshold 0.6). Both titles say 'double tape', but brands, dimensions and packaging differ; the image descriptor does not veto the lexical resemblance. SENKA single-tube artwork versus a three-tube lineup is a missed true match (0.4281). The pink/blue backdrop, object count and wording change, even though labels agree. These cases suggest variant-aware reranking and foreground/semantic image features, but those remedies were not tested. Conflicting modalities are visible in the text-missed watch pair whose pictures almost coincide and in the image-false-matched coffee/baby-powder pair whose titles identify unrelated goods. Missing fields were not observed; short titles, escaped text, promotional overlays and mixed product-variant lineups are the observed information-quality problems. No test-driven retuning followed these observations. Equal fusion improves validation F1 over text alone; extra text weight reduces it, while the hash override gives a modest gain. These are single-split observations, not significance claims. Exact figures and component ablations remain in the result tables.

Metric: macro per-listing 2|prediction intersection truth|/(|prediction|+|truth|), including self. Pair precision/recall exclude self and count directed pairs. Scores are on 0-1 scale. Full held-out gallery retrieval, no negative subsampling or top-K cap. See ../GUIDE.md for leakage controls, resource use and reproduction.
