# Shopee Product Matching

## Problem

E-commerce catalogues contain multiple listings for the same product. Titles can be abbreviated or noisy, while images may differ in crop, background, orientation or packaging. This project evaluates whether text and image signals can be combined to retrieve matching listings.

## Best recorded result

The selected configuration combines character-level TF-IDF similarity with handcrafted image descriptors and an override for equal, non-empty supplied perceptual hashes.

| Metric | Validation | Held-out test |
|---|---:|---:|
| Macro matching F1 | 0.7777 | 0.7692 |
| Pair precision | 0.7648 | 0.6544 |
| Pair recall | 0.6201 | 0.6789 |

The held-out test split contains 6,805 listings. These figures are from the local labelled split; they are **not Kaggle leaderboard scores**. The three-row public Kaggle test file was used only to check submission formatting.

## Method

1. **Text:** compare word-level and character-level TF-IDF representations using cosine similarity.
2. **Images:** compare HSV histograms, 4×4 spatial colour summaries, and low-frequency grayscale DCT coefficients.
3. **Fusion:** combine selected text and image similarities; evaluate a controlled text-weight change and an equal-weight fusion with a perceptual-hash override.
4. **Evaluation:** connect rows sharing a product group, exact image hash or normalized title before assigning 60/20/20 train/validation/test components (seed 2026). Fit TF-IDF on training titles only. Select thresholds on validation, then evaluate frozen configurations on the held-out test split.
5. **Error analysis:** inspect actual false matches and missed matches, alongside nearest-neighbour examples and threshold trade-offs.

## Key implementation details

- src/matching.py contains title normalization, image descriptors, duplicate-aware splitting, blockwise cosine scoring, fusion and matching metrics.
- src/run.py runs the data checks, feature generation, model selection and evaluation pipeline.
- src/reporting.py generates populated notebooks, figures, error tables and the PDF report.
- src/test_matching.py contains six focused tests for preprocessing, image features, split isolation, metrics, blockwise scoring and hash fusion.

## Results and limitations

The selected validation configuration reaches 0.7777 macro matching F1; its held-out test result is 0.7692. The image-only handcrafted representation is substantially weaker than text-image fusion in the recorded experiment. The equal-fusion and text-weighted variants show that increasing text weight does not automatically improve the held-out result.

The image features are intentionally lightweight and do not provide semantic visual understanding. Similar packaging, backgrounds, product variants and short/noisy titles remain difficult. Evaluation uses one component split and should not be interpreted as a statistical robustness claim or Kaggle competition ranking.

## Reproduction

See [GUIDE.md](GUIDE.md) for the dataset layout, dependencies, exact commands, split protocol, artifact handling and implementation details. Keep the raw Kaggle data and generated large artifacts outside Git.

Dataset: [Shopee - Price Match Guarantee](https://www.kaggle.com/competitions/shopee-product-matching/data).

## Context

This work was completed as part of an Intelligence SIG task. This overview documents the implementation and measured results without presenting the task as an independently originated competition entry.
