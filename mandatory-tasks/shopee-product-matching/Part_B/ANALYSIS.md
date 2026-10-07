Baseline: word-unigram TF-IDF and cosine. Experiment 1 adds word bigrams to test phrase specificity; experiment 2 replaces words with character 3-5 grams to test spelling/noise robustness. Each is fitted only on training titles (min_df=2, max_features=30000, sublinear TF, L2 normalization). Thresholds are chosen by validation matching F1. The threshold plot exposes precision/recall trade-offs; actual TP/FP/FN pairs are in error_examples.csv and the image sheet. These are lexical, not semantic, representations.

| model | split | threshold | matching_f1 | pair_precision | pair_recall |
|---|---|---|---|---|---|
| word | validation | 0.5000 | 0.7383 | 0.7387 | 0.5699 |
| word | test | 0.5000 | 0.7267 | 0.6023 | 0.6281 |
| word_bigram | validation | 0.5000 | 0.7125 | 0.7553 | 0.4844 |
| word_bigram | test | 0.5000 | 0.7075 | 0.6267 | 0.5330 |
| character | validation | 0.5000 | 0.7622 | 0.7610 | 0.6490 |
| character | test | 0.5000 | 0.7468 | 0.6007 | 0.6802 |
| self_only | validation | nan | 0.4575 | 0.0000 | 0.0000 |
| self_only | test | nan | 0.4653 | 0.0000 | 0.0000 |

Observation: validation favors **character**, matching F1 0.7622. All listed test configurations were frozen before evaluation. Differences on test are descriptive comparisons, not grounds for reselection. Threshold sensitivity and image/title examples accompany this table.

## Recorded-run observations and visual review

Observed experiments: character features improve validation matching F1 from word-unigram 0.7383 to 0.7622, while adding bigrams lowers it to 0.7125. Phrase sparsity is a plausible explanation, not an isolated causal finding. Actual positive control: two 3M VHB tape titles match despite spacing and punctuation differences (character cosine 0.6086, threshold 0.5). False positive: that 3M tape also matches JOYKO tape (0.6050) because generic 'double tape' wording dominates brand/width differences. The pictures show different packaging, so the textual decision conflicts with visible product differences. False negative: two nearly identical watch collages share label 3912088353 but title similarity is 0.4399; 'Quicksilver' versus 'QUIKSILVER' and different descriptive words are plausible contributors. Images could rescue this miss. Brand/model constraints might reduce false positives, but aggressive rules could also reject legitimate seller spelling variants; they were not added after test inspection.

Metric: macro per-listing 2|prediction intersection truth|/(|prediction|+|truth|), including self. Pair precision/recall exclude self and count directed pairs. Scores are on 0-1 scale. Full held-out gallery retrieval, no negative subsampling or top-K cap. See ../GUIDE.md for leakage controls, resource use and reproduction.
