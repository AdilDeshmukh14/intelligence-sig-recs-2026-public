# Machine Learning & Recommendation Systems

A collection of selected machine-learning implementations and experiments, with a focus on recommendation systems, product matching, and model evaluation.

## Featured project

### Shopee Product Matching — multimodal product retrieval

Builds a product-matching pipeline that identifies listings referring to the same underlying product using listing titles and product images.

**Best recorded configuration:** character-level TF-IDF + handcrafted image descriptors, with a perceptual-hash score override.

| Metric | Validation | Held-out test |
|---|---:|---:|
| Macro matching F1 | 0.7777 | 0.7692 |
| Pair precision | 0.7648 | 0.6544 |
| Pair recall | 0.6201 | 0.6789 |

The held-out test split contains 6,805 listings. These are local split results, **not Kaggle leaderboard scores**. The public Kaggle test file was used only for a submission-format check.

**What the implementation covers**
- Text representations: word and character TF-IDF.
- Image representations: HSV histograms, spatial colour features and low-frequency DCT features.
- Multimodal score fusion and an optional perceptual-hash signal.
- Duplicate-aware connected-component splitting to reduce leakage across train, validation and test.
- Validation-based threshold selection, held-out evaluation and concrete false-positive / false-negative analysis.
- CPU-conscious blockwise similarity computation and reproducible experiment outputs.

Start with the [project overview](mandatory-tasks/shopee-product-matching/PROJECT.md), then see the [implementation guide](mandatory-tasks/shopee-product-matching/GUIDE.md), [source code](mandatory-tasks/shopee-product-matching/src/) and [final report](mandatory-tasks/shopee-product-matching/Final/report.pdf).

## Other selected work

### Recommendation systems: collaborative filtering to DLRM
A progression from neighborhood methods and matrix factorization to a neural click-through-rate model and a DLRM-style architecture.

- [Project overview and task structure](mandatory-tasks/recommender-systems-cf-to-dlrm/README.md)
- [Collaborative filtering implementation](mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/01_CollaborativeFiltering/run_cf.py)
- [Neural CTR implementation](mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/02_NeuralCTR/run_ctr.py)
- [DLRM implementation](mandatory-tasks/recommender-systems-cf-to-dlrm/RecommendationTasks/03_DLRM/run_dlrm.py)

### Neural ODEs
A controlled dynamical-systems experiment comparing a Neural ODE with a recurrent baseline, including parameter-held-out trajectories and noisy observations.

- [Implementation](non-mandatory-tasks/neural-odes/model.py)
- [Experiment report](non-mandatory-tasks/neural-odes/results/REPORT.md)

## Reproducibility and scope

Each project folder contains its own dependencies, implementation notes, recorded results and reproduction guidance. Dataset files and large intermediate artifacts are kept outside the repository where appropriate.

This repository is a public portfolio snapshot of selected work completed in the context of Intelligence SIG activities. It is not a claim that every task prompt or elective folder represents a completed project. See [publication notes](submission/PUBLIC-REVIEW.md) for the snapshot's scope and checks.
