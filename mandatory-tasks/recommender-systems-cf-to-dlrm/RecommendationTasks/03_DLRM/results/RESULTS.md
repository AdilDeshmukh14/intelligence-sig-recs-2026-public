# DLRM results

Selected dot_d8, epoch 2, threshold 0.07.

| Split | Model | ROC-AUC | AP | Log loss | Accuracy | F1 | Precision | Recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| validation | NeuralCTR_recorded | 0.723155 | 0.081349 | 0.131717 | 0.940250 | 0.146429 | 0.134868 | 0.160156 |
| test | NeuralCTR_recorded | 0.694626 | 0.080961 | 0.138766 | 0.938500 | 0.102190 | 0.100000 | 0.104478 |
| validation | DLRM_at_validation_F1_threshold | 0.716709 | 0.080053 | 0.133076 | 0.920000 | 0.137466 | 0.104938 | 0.199219 |
| test | DLRM_at_validation_F1_threshold | 0.694625 | 0.075094 | 0.139808 | 0.918400 | 0.118790 | 0.093063 | 0.164179 |

Thresholds are selected separately on validation with the same policy. All threshold-0.5 metrics and trapezoidal PR-AUC are also in comparison.csv.

| Experiment | Best epoch | Validation loss | Validation AUC | Parameters | Seconds |
|---|---:|---:|---:|---:|---:|
| dot_d4 | 2 | 0.133628 | 0.708535 | 128857 | 4.12 |
| dot_d8 | 2 | 0.133076 | 0.716709 | 232209 | 4.53 |
| concat_d4_ablation | 2 | 0.133220 | 0.712666 | 113049 | 2.88 |

![ablation](ablation.svg)

![dot_d4_learning](dot_d4_learning.svg)

![dot_d8_learning](dot_d8_learning.svg)

![concat_d4_ablation_learning](concat_d4_ablation_learning.svg)

![test_reliability](test_reliability.svg)

![test_precision_recall](test_precision_recall.svg)
