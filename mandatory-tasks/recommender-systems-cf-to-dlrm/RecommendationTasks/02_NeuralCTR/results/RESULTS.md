# Neural CTR results

Selected **small**, epoch 3, validation-F1 threshold **0.11**.

| Split | Model | ROC-AUC | PR-AUC (AP) | Accuracy | Log loss | F1 | Precision | Recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| validation | constant_prevalence | 0.500000 | 0.032000 | 0.968000 | 0.141627 | 0.000000 | 0.000000 | 0.000000 |
| validation | selected_at_0.5 | 0.723155 | 0.081349 | 0.968000 | 0.131717 | 0.000000 | 0.000000 | 0.000000 |
| validation | selected_at_validation_F1_threshold | 0.723155 | 0.081349 | 0.940250 | 0.131717 | 0.146429 | 0.134868 | 0.160156 |
| test | constant_prevalence | 0.500000 | 0.033500 | 0.966500 | 0.146741 | 0.000000 | 0.000000 | 0.000000 |
| test | selected_at_0.5 | 0.694626 | 0.080961 | 0.966500 | 0.138766 | 0.000000 | 0.000000 | 0.000000 |
| test | selected_at_validation_F1_threshold | 0.694626 | 0.080961 | 0.938500 | 0.138766 | 0.102190 | 0.100000 | 0.104478 |

AP is the primary PR-AUC convention; trapezoidal PR-AUC is also recorded in CSV. Threshold-free scores are shared between threshold rows.

## Architecture experiments

| Model | Hidden layers | Dropout | Best epoch | Validation loss | Validation AP | Seconds |
|---|---|---:|---:|---:|---:|---:|
| small | [32] | 0.0 | 3 | 0.131717 | 0.081349 | 4.09 |
| deeper | [64, 32] | 0.0 | 2 | 0.132261 | 0.076794 | 3.30 |
| deeper_dropout | [64, 32] | 0.2 | 2 | 0.132495 | 0.075985 | 3.62 |

![architecture_comparison](architecture_comparison.svg)

![small_learning](small_learning.svg)

![deeper_learning](deeper_learning.svg)

![deeper_dropout_learning](deeper_dropout_learning.svg)

![validation_reliability](validation_reliability.svg)

![test_reliability](test_reliability.svg)

![test_precision_recall](test_precision_recall.svg)
