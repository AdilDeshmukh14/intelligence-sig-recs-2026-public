# Final comparison across the three recommender stages

## What changes at each stage

| Stage | Information used | Mechanism | What it adds | Main cost/limitation |
|---|---|---|---|---|
| CF neighborhood | User/movie IDs and observed ratings | Similar users' centered ratings | Behavior-based personalization with inspectable neighbors | Sparse overlap, cold start, similarity storage |
| CF matrix factorization | User/movie IDs and ratings | User/item vectors, one dot product and biases | Compact learned preferences and fast pair scoring | Cold start, limited input/context, training budget |
| Neural CTR | 13 numeric and 26 categorical advertising fields | Embeddings and numbers concatenated into an MLP | Contextual binary probability prediction and nonlinear combinations | Many embeddings, memorization, rare categories |
| DLRM | Exactly the same CTR fields/preprocessing | Bottom MLP, embeddings, explicit pairwise dots, top MLP | A structured feature-interaction mechanism | Common vector width, interaction tensors and additional parameters |

These are architectural capabilities, not a guarantee of monotonically improving scores. The fields are anonymized; we do not claim any particular field is a user, ad, or campaign ID.

## CF: separate rating-prediction experiment

MovieLens 100K, 71,953 training / 8,047 validation / 20,000 test ratings. These are the completed CF run's recorded results; no CF model was rerun or altered.

| CF method | Validation RMSE | Validation MAE | Test RMSE | Test MAE |
|---|---:|---:|---:|---:|
| Global mean | 1.115805 | 0.935792 | 1.153689 | 0.968262 |
| User-neighborhood, k=20 | 0.942705 | 0.740109 | 0.972015 | 0.762880 |
| Matrix factorization, d=8 | 0.970272 | 0.774620 | 0.997034 | 0.797739 |

Neighborhood CF had better rating error in that run; MF scored pairs much faster. MF was still improving at its 300-epoch cap, so this does not establish its best possible performance. This is a held-out-rating experiment, not future-time recommendation simulation.

**Do not compare these RMSE/MAE numbers directly with CTR AUC/log loss.** CF uses another dataset, target, split and objective. There is no valid single cross-task numerical leaderboard.

## Directly comparable CTR and DLRM results

Both models use exactly the same 32,000 training / 8,000 validation / 10,000 test rows, training-only preprocessing and seed policy. They share unweighted BCE, Adam 0.001, weight decay 0.00001, batch size 512, maximum 25 epochs, patience 4, validation-log-loss model selection and the same validation-F1 threshold rule. Their selected architectures and thresholds differ. Neural CTR values below are read from its existing results, not rerun.

| Model | Validation ROC-AUC | Validation AP | Validation log loss | Test ROC-AUC | Test AP | Test log loss |
|---|---:|---:|---:|---:|---:|---:|
| Constant prevalence | 0.500000 | 0.032000 | 0.141627 | 0.500000 | 0.033500 | 0.146741 |
| Neural CTR, hidden 32 | 0.723155 | 0.081349 | 0.131717 | 0.694626 | 0.080961 | 0.138766 |
| DLRM, d=8 | 0.716709 | 0.080053 | 0.133076 | 0.694625 | 0.075094 | 0.139808 |

| Selected operating point | Threshold | Test accuracy | Test F1 | Test precision | Test recall |
|---|---:|---:|---:|---:|---:|
| Neural CTR | 0.11 | 0.938500 | 0.102190 | 0.100000 | 0.104478 |
| DLRM | 0.07 | 0.918400 | 0.118790 | 0.093063 | 0.164179 |

At threshold 0.5 both neural models classify every test row as non-click, yielding 96.65% accuracy and zero F1. Their selected operating points trade false positives for recall differently. A real application needs explicit error costs or an operating constraint; maximizing validation F1 is only the declared demonstration policy.

## What the evidence supports

Both neural approaches improve ranking and log loss relative to a constant probability. This small DLRM does **not** improve overall probability quality over the existing vanilla network: test ROC-AUC is essentially tied, AP is lower and log loss is higher. Its F1/recall advantage comes with a precision/accuracy tradeoff at a different selected threshold. Do not promote that isolated metric into a general superiority claim.

The d4 concatenation ablation has lower validation loss than d4 dot interactions; d8 dots improve on d4 dots. Combined with rapid overfitting, this suggests that explicit interactions and extra capacity are not automatically beneficial at this sample size. One seed and the non-parameter-matched ablation do not establish statistical significance or a universal architecture ranking.

DLRM's practical gain here is a correct, inspectable implementation of context-sensitive pairwise interactions. The additional complexity is measurable: 232,209 parameters versus Neural CTR's 107,189, a dense projection, an interaction tensor, and a larger top input. A simpler model remains competitive and easier to justify on this dataset.

All stages include tests, documented choices and recorded results. This completes the implementation progression requested for Mandatory Task 1; it does not claim that external repository submission steps have been completed.
