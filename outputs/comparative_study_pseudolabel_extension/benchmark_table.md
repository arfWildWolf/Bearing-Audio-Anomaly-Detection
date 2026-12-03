# Comparative benchmark

Rows are grouped by paradigm and sorted by DCASE Ω, then pAUC, descending.
Historical rows retain their original evaluation basis; do not compare
cross-validation and held-out values as if they were the same split.

| Paradigm | Model | Evaluation basis | Ω | ROC AUC | pAUC@0.1 | F1 | Precision | Recall | Specificity | FP | FN | N |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Supervised Oracle | Small MLP + kNN and autoencoder features | 5-fold CV mean on historical calibration data | 0.750 | 0.782 | 0.720 | 0.470 | 0.950 | 0.343 | 0.986 | 1 | 46 | 140 |
| Supervised Oracle | Small MLP + kNN | 5-fold CV mean on historical calibration data | 0.737 | 0.780 | 0.698 | 0.471 | 0.933 | 0.343 | 0.986 | 1 | 46 | 140 |
| Supervised Oracle | Small MLP + normal training examples | 5-fold CV mean on historical calibration data | 0.732 | 0.769 | 0.698 | 0.493 | 0.920 | 0.371 | 0.971 | 2 | 44 | 140 |
| Supervised Oracle | Large MLP + kNN | 5-fold CV mean on historical calibration data | 0.720 | 0.794 | 0.658 | 0.513 | 0.785 | 0.400 | 0.929 | 5 | 42 | 140 |
| Supervised Oracle | Large MLP | 5-fold CV mean on historical calibration data | 0.709 | 0.773 | 0.655 | 0.498 | 0.774 | 0.386 | 0.929 | 5 | 43 | 140 |
| Supervised Oracle | RBF SVM | 5-fold CV mean on historical calibration data | 0.706 | 0.774 | 0.649 | 0.607 | 0.861 | 0.486 | 0.914 | 6 | 36 | 140 |
| Supervised Oracle | RBF SVM + kNN | 5-fold CV mean on historical calibration data | 0.702 | 0.782 | 0.637 | 0.619 | 0.868 | 0.500 | 0.914 | 6 | 35 | 140 |
| Supervised Oracle | Selected supervised small_normal_rank | Held-out labeled subset | 0.682 | 0.781 | 0.605 | 0.400 | 0.800 | 0.267 | 0.933 | 2 | 22 | 60 |
| Supervised Oracle | Supervised MLP + kNN + autoencoder feature stack | Held-out labeled subset | 0.661 | 0.769 | 0.579 | 0.400 | 0.800 | 0.267 | 0.933 | 2 | 22 | 60 |
| Supervised Oracle | Small MLP, calibration only + kNN | 5-fold CV mean on historical calibration data | 0.629 | 0.717 | 0.561 | 0.428 | 0.751 | 0.314 | 0.886 | 8 | 48 | 140 |
| Supervised Oracle | Small MLP, calibration examples only | 5-fold CV mean on historical calibration data | 0.625 | 0.718 | 0.553 | 0.386 | 0.703 | 0.286 | 0.871 | 9 | 50 | 140 |
| Supervised Oracle | Dual-channel near/far supervised candidate | No real mono-data evaluation; synthetic smoke test only | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| Strictly Unsupervised | logmel_envelope_2model_fusion | Held-out labeled test set (normal-only train/calibration) | 0.633 | 0.656 | 0.612 | 0.490 | 0.691 | 0.380 | 0.830 | 17 | 62 | 200 |
| Strictly Unsupervised | freqwise_logmel_full_envelope_fusion | Held-out labeled test set (normal-only train/calibration) | 0.633 | 0.656 | 0.612 | 0.490 | 0.691 | 0.380 | 0.830 | 17 | 62 | 200 |
| Strictly Unsupervised | freqwise_logmel_knn_rank | Held-out labeled test set (normal-only train/calibration) | 0.630 | 0.669 | 0.595 | 0.522 | 0.689 | 0.420 | 0.810 | 19 | 58 | 200 |
| Strictly Unsupervised | merl_beater_3model_fusion | Held-out labeled test set (normal-only train/calibration) | 0.624 | 0.651 | 0.599 | 0.509 | 0.646 | 0.420 | 0.770 | 23 | 58 | 200 |
| Strictly Unsupervised | logmel_knn_normal_rank | Held-out labeled test set (normal-only train/calibration) | 0.618 | 0.652 | 0.587 | 0.487 | 0.679 | 0.380 | 0.820 | 18 | 62 | 200 |
| Strictly Unsupervised | bearing_envelope_knn_rank | Held-out labeled test set (normal-only train/calibration) | 0.607 | 0.628 | 0.588 | 0.465 | 0.655 | 0.360 | 0.810 | 19 | 64 | 200 |
| Strictly Unsupervised | envelope_dilated_fusion_ensemble | Held-out labeled test set (normal-only train/calibration) | 0.605 | 0.616 | 0.594 | 0.444 | 0.642 | 0.340 | 0.810 | 19 | 66 | 200 |
| Strictly Unsupervised | hybrid_rank_fusion_ensemble | Held-out labeled test set (normal-only train/calibration) | 0.596 | 0.631 | 0.564 | 0.467 | 0.582 | 0.390 | 0.720 | 28 | 61 | 200 |
| Strictly Unsupervised | kmeans_pseudolabel_mlp_knn_rank | Held-out labeled test set (normal-only train/calibration) | 0.587 | 0.618 | 0.560 | 0.471 | 0.679 | 0.360 | 0.830 | 17 | 64 | 200 |
| Strictly Unsupervised | multiscale_dilated_ae_rank | Held-out labeled test set (normal-only train/calibration) | 0.571 | 0.557 | 0.585 | 0.374 | 0.667 | 0.260 | 0.870 | 13 | 74 | 200 |
| Strictly Unsupervised | freqwise_3way_fusion_ensemble | Held-out labeled test set (normal-only train/calibration) | 0.570 | 0.607 | 0.537 | 0.384 | 0.609 | 0.280 | 0.820 | 18 | 72 | 200 |
| Strictly Unsupervised | freqwise_2way_fusion_ensemble | Held-out labeled test set (normal-only train/calibration) | 0.565 | 0.606 | 0.530 | 0.343 | 0.600 | 0.240 | 0.840 | 16 | 76 | 200 |
| Strictly Unsupervised | arcface_attr_mahalanobis | Held-out labeled test set (normal-only train/calibration) | 0.518 | 0.541 | 0.497 | 0.583 | 0.543 | 0.630 | 0.470 | 53 | 37 | 200 |
| Strictly Unsupervised | Historical normal-only reconstruction autoencoder | Full labeled test set | 0.517 | 0.513 | 0.521 | 0.197 | 0.545 | 0.120 | 0.900 | 10 | 88 | 200 |
| Strictly Unsupervised | freqwise_envelope_knn_rank | Held-out labeled test set (normal-only train/calibration) | 0.490 | 0.477 | 0.504 | 0.294 | 0.556 | 0.200 | 0.840 | 16 | 80 | 200 |
