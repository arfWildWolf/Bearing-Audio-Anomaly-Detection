# Bearing anomaly model results

This page consolidates every recorded model comparison and held-out result
available in the repository. It distinguishes supervised and unsupervised
training and records which experiments have no real-data result. The source
artifacts linked below retain full-precision values and per-file scores.

## Dataset and evaluation protocols

The current dataset contains 1,000 normal WAV files in `bearing/train` and
200 labeled WAV files in `bearing/test` (100 normal, 100 anomalous). The
training split contains 990 source-domain and 10 target-domain recordings.

The supervised comparison uses five-fold stratified cross-validation within a
calibration partition. Across five disjoint folds, it evaluates 70 normal and
70 anomalous clips (14 of each per fold).
Model selection uses mean fold F1, with a pre-set consistency rule for larger
models. The selected supervised checkpoint's final evaluation uses a reserved
60-clip subset (30 normal, 30 anomalous).

The standalone unsupervised evaluation uses all 200 test clips only after
fitting and threshold calibration are complete. Its results are not directly
comparable to the supervised 60-clip holdout because the evaluation sample
sizes and thresholds differ.

## Supervised cross-validation results

All rows below are from the same five-fold calibration comparison. “Fold FP”
is the total false positives across folds. The rate shown is total fold false
positives divided by the 70 normal clips pooled across the five disjoint folds.

| Candidate | Mean fold F1 | Pooled F1 | Mean fold F2 | Mean recall | Mean ROC AUC | Mean pAUC@0.1 | Mean average precision | Fold FP | Fold FP rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Small MLP, calibration examples only | 0.386 | 0.404 | 0.317 | 0.286 | 0.718 | 0.553 | 0.668 | 9 | 0.129 |
| Small MLP, calibration only + kNN | 0.428 | 0.440 | 0.351 | 0.314 | 0.717 | 0.561 | 0.663 | 8 | 0.114 |
| Small MLP + normal training examples | 0.493 | 0.531 | 0.410 | 0.371 | 0.769 | 0.698 | 0.771 | 2 | 0.029 |
| Small MLP + kNN | 0.471 | 0.505 | 0.382 | 0.343 | 0.780 | 0.698 | 0.784 | 1 | 0.014 |
| Small MLP + kNN and autoencoder features | 0.470 | 0.505 | 0.382 | 0.343 | 0.782 | 0.720 | 0.793 | 1 | 0.014 |
| Large MLP | 0.498 | 0.529 | 0.423 | 0.386 | 0.773 | 0.655 | 0.747 | 5 | 0.071 |
| Large MLP + kNN | 0.513 | 0.544 | 0.438 | 0.400 | 0.794 | 0.658 | 0.766 | 5 | 0.071 |
| RBF SVM | 0.607 | 0.618 | 0.527 | 0.486 | 0.774 | 0.649 | 0.758 | 6 | 0.086 |
| RBF SVM + kNN | 0.619 | 0.631 | 0.540 | 0.500 | 0.782 | 0.637 | 0.756 | 6 | 0.086 |

Fold-level F1, pAUC, and false-positive counts are shown in fold order 1–5.

| Candidate | Fold F1 | Fold pAUC@0.1 | Fold FP |
|---|---|---|---|
| Small MLP, calibration examples only | 0.333 / 0.615 / 0.316 / 0.444 / 0.222 | 0.552 / 0.526 / 0.513 / 0.676 / 0.500 | 1 / 4 / 2 / 0 / 2 |
| Small MLP, calibration only + kNN | 0.353 / 0.583 / 0.316 / 0.571 / 0.316 | 0.623 / 0.535 / 0.513 / 0.619 / 0.513 | 0 / 3 / 2 / 1 / 2 |
| Small MLP + normal training examples | 0.353 / 0.667 / 0.316 / 0.880 / 0.250 | 0.613 / 0.774 / 0.513 / 0.936 / 0.652 | 0 / 0 / 2 / 0 / 0 |
| Small MLP + kNN | 0.444 / 0.444 / 0.235 / 0.880 / 0.353 | 0.637 / 0.770 / 0.528 / 0.914 / 0.643 | 0 / 0 / 1 / 0 / 0 |
| Small MLP + kNN and autoencoder features | 0.444 / 0.444 / 0.333 / 0.880 / 0.250 | 0.631 / 0.856 / 0.552 / 0.936 / 0.628 | 0 / 0 / 1 / 0 / 0 |
| Large MLP | 0.381 / 0.783 / 0.125 / 0.783 / 0.421 | 0.509 / 0.836 / 0.504 / 0.821 / 0.607 | 3 / 0 / 1 / 0 / 1 |
| Large MLP + kNN | 0.455 / 0.783 / 0.125 / 0.783 / 0.421 | 0.518 / 0.825 / 0.504 / 0.838 / 0.607 | 3 / 0 / 1 / 0 / 1 |
| RBF SVM | 0.476 / 0.444 / 0.696 / 0.750 / 0.667 | 0.539 / 0.765 / 0.668 / 0.693 / 0.579 | 2 / 0 / 1 / 1 / 2 |
| RBF SVM + kNN | 0.476 / 0.526 / 0.667 / 0.815 / 0.609 | 0.539 / 0.701 / 0.758 / 0.618 / 0.566 | 2 / 0 / 0 / 2 / 2 |

The RBF SVM + kNN had the highest mean and pooled CV F1, but did not win at
least four of five folds. The selection rule required four wins and an improved
mean F1, so it was not eligible. The selected `small_normal_rank` checkpoint
uses the small MLP with normal training examples and normal-rank calibration.

## Supervised held-out results

The table contains the complete key metric set emitted by `_metrics` for the
selected supervised model and the separate autoencoder-feature-stack
experiment. Both reports evaluate the same 60 held-out clips.

| Model | F1 | F2 | Precision | Recall | Specificity | Accuracy | Balanced accuracy | MCC | ROC AUC | pAUC@0.1 | Average precision | FP | FN | TP | TN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Selected small supervised MLP (`small_normal_rank`) | 0.400 | 0.308 | 0.800 | 0.267 | 0.933 | 0.600 | 0.600 | 0.268 | 0.781 | 0.605 | 0.751 | 2 | 22 | 8 | 28 |
| Supervised MLP + kNN + autoencoder features | 0.400 | 0.308 | 0.800 | 0.267 | 0.933 | 0.600 | 0.600 | 0.268 | 0.769 | 0.579 | 0.725 | 2 | 22 | 8 | 28 |

The standalone autoencoder feature stack did not improve held-out thresholded
metrics or ranking metrics over the selected supervised model.

## Standalone unsupervised autoencoder

This is a distinct model and checkpoint. It trains on normal recordings only;
the test labels are used only after training to calculate the evaluation
metrics.

| Setting | Result |
|---|---|
| Training partitions | 800 fit / 100 early stopping / 100 threshold calibration |
| Training epochs | 40; best validation loss at epoch 40 |
| Best validation reconstruction loss | 0.140969 |
| Threshold FPR cap | 0.1 |
| Normal calibration false positives | 9 / 100 (0.09) |
| Calibration domains | 99 source, 1 target; target falls back to pooled threshold |
| Overall threshold | 0.188221 |
| Source threshold | 0.188221 |
| Test evaluation | 200 clips; 100 normal and 100 anomalous |
| Runtime | CUDA, NVIDIA GeForce RTX 5060 Laptop GPU; seed 42 |

| Metric | Held-out result |
|---|---:|
| F1 / precision-recall harmonic mean | 0.197 |
| F2 | 0.142 |
| Precision | 0.545 |
| Recall / sensitivity | 0.120 |
| Specificity | 0.900 |
| Accuracy / balanced accuracy | 0.510 / 0.510 |
| Matthews correlation coefficient | 0.032 |
| ROC AUC | 0.513 |
| Standardized pAUC, FPR <= 0.1 | 0.521 |
| Average precision | 0.548 |
| False positives / false negatives | 10 / 88 |
| True positives / true negatives | 12 / 90 |
| Confusion matrix, normal then anomaly | `[[90, 10], [88, 12]]` |

The ranking metrics are near chance and recall is low. Treat this as a
working unsupervised baseline, not a successful detector or a replacement for
the supervised model. In particular, the single target-domain calibration
recording is too few to form a useful target-specific threshold.

## Experiments without comparable real-data results

- The stereo near/far candidate was smoke-tested with synthetic audio only;
  the bundled recordings are mono, so no bearing-dataset score exists.
- BEATs and EAT embeddings were not benchmarked because model weights are not
  included in the workspace.
- The pre-existing `outputs/bearing_autoencoder.pt` was used as a latent
  feature source in the supervised feature-stack experiments. The repository
  has no standalone anomaly-detection metrics for that older checkpoint.

## Result artifacts and reproduction

- [Supervised held-out metrics](outputs/metrics.json)
- [Full supervised cross-validation results, including every fold](outputs/model_comparison.json)
- [Autoencoder feature-stack held-out metrics](outputs/autoencoder_feature_stack_candidate/metrics.json)
- [Unsupervised held-out metrics and training history](outputs/unsupervised/metrics.json)
- [Unsupervised per-file scores](outputs/unsupervised/scores.csv)
- [Unsupervised checkpoint](outputs/unsupervised/bearing_unsupervised_autoencoder.pt)

Re-run the supervised cross-validation with:

```powershell
python bearing_anomaly.py compare --device cuda
```

Train the standalone unsupervised baseline with:

```powershell
python bearing_anomaly.py unsupervised-train --device cuda
```

## Four-model strictly unsupervised comparison

The separate `comparative_study.py` run adds four normal-only models and a
normal-only k-NN feature view used only inside the fusion model. It split the
1,000 normal training clips into 800 fit, 100 early-stopping, and 100
threshold-calibration clips. Test labels were read only after every new model
and threshold had been fitted. The evaluation uses all 200 labeled test clips
(100 normal, 100 anomalous).

| Paradigm | Model | DCASE Ω | ROC AUC | pAUC@0.1 | F1 | Calibration FPR | Test FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| Strictly Unsupervised | `bearing_envelope_knn_rank` | 0.6073 | 0.6283 | 0.5876 | 0.465 | 0.090 | 0.190 |
| Strictly Unsupervised | `hybrid_rank_fusion_ensemble` | 0.5973 | 0.6322 | 0.5661 | 0.538 | 0.090 | 0.330 |
| Strictly Unsupervised | `multiscale_dilated_ae_rank` | 0.5709 | 0.5439 | 0.6008 | 0.372 | 0.090 | 0.180 |
| Strictly Unsupervised | `arcface_attr_mahalanobis` | 0.5275 | 0.5410 | 0.5147 | 0.573 | 0.100 | 0.570 |

Ω is the harmonic mean of ROC AUC and standardized pAUC at FPR <= 0.1.
Threshold calibration met the requested <=0.1 calibration FPR. Held-out FPR
was higher for all four models, especially ArcFace; the calibration constraint
does not guarantee future or shifted-domain FPR.

For historical cross-validation rows, Ω is calculated from the stored mean
fold ROC AUC and mean fold pAUC. New strictly unsupervised rows use the
full-test-set metrics. These values therefore retain different evaluation
bases rather than claiming a matched-split comparison.

The envelope model ranked highest by Ω. The fusion model had the highest F1,
but its held-out FPR was 0.33. No MERL benchmark or result is included in the
repository, so these results do not establish that any model outperforms MERL.
The historical supervised models remain intact as oracle references; their
cross-validation and held-out rows retain their original evaluation bases.

The complete table is grouped by `Supervised Oracle` and `Strictly
Unsupervised`, then sorted by Ω and pAUC descending. It includes all recorded
historical candidates and all four new models:
[sorted table](outputs/comparative_study/benchmark_table.md),
[CSV export](outputs/comparative_study/benchmark.csv),
[full metrics](outputs/comparative_study/metrics.json), and
[per-file scores](outputs/comparative_study/per_file_scores.csv).
The four new checkpoints are in
[`outputs/comparative_study/checkpoints/`](outputs/comparative_study/checkpoints/).

Re-run into a new or empty output directory:

```powershell
python comparative_study.py --device cuda
```

## Normal-only benchmark extension

The extension adds standalone cosine k-NN on L2-normalized 640-dimensional
log-mel summaries and an ArcFace-free rank ensemble. The ensemble uses fixed
normal-rank weights: 0.45 envelope k-NN, 0.35 dilated autoencoder, and 0.20
log-mel k-NN. Its threshold is recalibrated from normal-only calibration
ranks. No anomaly labels influence fitting, weights, or threshold selection.

This command re-evaluates all six unsupervised methods into a separate
directory. It does not overwrite the original
`outputs/comparative_study/` reports, checkpoints, or metrics:

```powershell
python comparative_study.py --device cuda --output-dir outputs/comparative_study_extension
```

The run used 800 normal fit clips, 100 normal early-stopping clips, and 100
normal threshold-calibration clips. The table below sorts unsupervised models
by Ω, then pAUC, descending.

| Paradigm | Model | DCASE Ω | ROC AUC | pAUC@0.1 | F1 | Calibration FPR | Test FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| Strictly Unsupervised | `logmel_knn_normal_rank` | 0.6175 | 0.6520 | 0.5866 | 0.487 | 0.090 | 0.180 |
| Strictly Unsupervised | `bearing_envelope_knn_rank` | 0.6073 | 0.6282 | 0.5876 | 0.465 | 0.090 | 0.190 |
| Strictly Unsupervised | `envelope_dilated_fusion_ensemble` | 0.6013 | 0.6126 | 0.5905 | 0.430 | 0.090 | 0.240 |
| Strictly Unsupervised | `hybrid_rank_fusion_ensemble` | 0.5973 | 0.6321 | 0.5661 | 0.538 | 0.090 | 0.330 |
| Strictly Unsupervised | `multiscale_dilated_ae_rank` | 0.5709 | 0.5436 | 0.6011 | 0.384 | 0.090 | 0.180 |
| Strictly Unsupervised | `arcface_attr_mahalanobis` | 0.5275 | 0.5410 | 0.5147 | 0.573 | 0.100 | 0.570 |

Log-mel k-NN achieved the highest Ω and ROC AUC in this run. The dilated
autoencoder retained the highest pAUC. The new fusion scored higher Ω than
the previous ArcFace-containing fusion (0.6013 vs. 0.5973). Calibration FPR
met the <=0.1 constraint for all six models, but held-out FPR remained higher
for every model. No MERL benchmark is available, so these results do not
establish outperformance over MERL.

The merged, paradigm-grouped output preserves historical rows and adds all
six unsupervised results:
[sorted benchmark table](outputs/comparative_study_extension/benchmark_table.md),
[CSV export](outputs/comparative_study_extension/benchmark.csv),
[full metrics](outputs/comparative_study_extension/metrics.json), and
[per-file scores](outputs/comparative_study_extension/per_file_scores.csv).
The new checkpoints are in
[`outputs/comparative_study_extension/checkpoints/`](outputs/comparative_study_extension/checkpoints/).

## Frequency-wise benchmark extension

The next version adds a frequency-wise log-mel memory bank and a clean
two-model fusion. The scorer splits each 640-dimensional summary into eight
contiguous 80-dimensional bands, L2-normalizes each band, computes cosine
k-NN distance per band against normal fit clips, and aggregates with
temperature-scaled log-mean-exp before normal-rank calibration.

The fusion uses only `freqwise_logmel_knn_rank` (0.65) and
`bearing_envelope_knn_rank` (0.35). It excludes the dilated autoencoder and
ArcFace. We recalibrated its decision threshold on normal-only calibration
ranks. Test labels are read only after all fitting and calibration.

Run used 800 normal fit clips, 100 normal early-stopping clips, and 100
normal threshold-calibration clips. The table is sorted by DCASE Ω and pAUC
descending within the strictly unsupervised group.

| Paradigm | Model | DCASE Ω | ROC AUC | pAUC@0.1 | F1 | Calibration FPR | Test FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| Strictly Unsupervised | `logmel_envelope_2model_fusion` | 0.6332 | 0.6563 | 0.6117 | 0.490 | 0.090 | 0.170 |
| Strictly Unsupervised | `freqwise_logmel_knn_rank` | 0.6299 | 0.6689 | 0.5951 | 0.522 | 0.090 | 0.190 |
| Strictly Unsupervised | `logmel_knn_normal_rank` | 0.6175 | 0.6520 | 0.5866 | 0.487 | 0.090 | 0.180 |
| Strictly Unsupervised | `bearing_envelope_knn_rank` | 0.6073 | 0.6282 | 0.5876 | 0.465 | 0.090 | 0.190 |
| Strictly Unsupervised | `envelope_dilated_fusion_ensemble` | 0.6023 | 0.6134 | 0.5916 | 0.444 | 0.090 | 0.190 |
| Strictly Unsupervised | `hybrid_rank_fusion_ensemble` | 0.5973 | 0.6321 | 0.5661 | 0.538 | 0.090 | 0.330 |
| Strictly Unsupervised | `multiscale_dilated_ae_rank` | 0.5710 | 0.5440 | 0.6008 | 0.372 | 0.090 | 0.180 |
| Strictly Unsupervised | `arcface_attr_mahalanobis` | 0.5275 | 0.5410 | 0.5147 | 0.573 | 0.100 | 0.570 |

Two-model fusion led this run by Ω and pAUC. Frequency-wise k-NN had the
highest ROC AUC (0.6689). All calibration FPRs were <= 0.1, but held-out FPR
was higher for every model. Against the user-provided MERL reference Ω
0.6407, fusion remains 0.0075 lower. This is not a matched-protocol result,
and does not show MERL was reproduced or outperformed.

This run writes to a new directory and leaves earlier comparative outputs
unchanged. Its paradigm-grouped, Ω/pAUC-sorted artifacts are:
[benchmark table](outputs/comparative_study_freqwise_extension/benchmark_table.md),
[CSV export](outputs/comparative_study_freqwise_extension/benchmark.csv),
[full metrics](outputs/comparative_study_freqwise_extension/metrics.json), and
[per-file scores](outputs/comparative_study_freqwise_extension/per_file_scores.csv).
The eight checkpoints are in
[`outputs/comparative_study_freqwise_extension/checkpoints/`](outputs/comparative_study_freqwise_extension/checkpoints/).

Run the frequency-wise extension with:

```powershell
python comparative_study.py --device cuda --output-dir outputs/comparative_study_freqwise_extension
```

## Frequency-wise envelope and transient-AE fusion extension

The envelope modulation scorer divides its 128-bin Hilbert-envelope spectrum
into eight 16-feature chunks, L2-normalizes each chunk, and scores cosine
k-NN distances against normal fit clips. Temperature-scaled log-mean-exp
combines the chunk scores before normal-rank calibration.

The two new rank fusions use only normal-rank calibrated component scores:

- `freqwise_3way_fusion_ensemble`: 0.55 frequency-wise log-mel k-NN, 0.35
  frequency-wise envelope k-NN, and 0.10 multiscale dilated AE.
- `freqwise_2way_fusion_ensemble`: 0.60 frequency-wise log-mel k-NN and 0.40
  frequency-wise envelope k-NN.

Both thresholds were recalibrated on normal-only validation ranks. The run
used 800 normal fit clips, 100 normal early-stopping clips, and 100 normal
threshold-calibration clips. The 11-model table below sorts unsupervised
results by Ω and pAUC descending.

| Paradigm | Model | DCASE Ω | ROC AUC | pAUC@0.1 | F1 | Calibration FPR | Test FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| Strictly Unsupervised | `logmel_envelope_2model_fusion` | 0.6332 | 0.6563 | 0.6117 | 0.490 | 0.090 | 0.170 |
| Strictly Unsupervised | `freqwise_logmel_knn_rank` | 0.6299 | 0.6689 | 0.5951 | 0.522 | 0.090 | 0.190 |
| Strictly Unsupervised | `logmel_knn_normal_rank` | 0.6175 | 0.6520 | 0.5866 | 0.487 | 0.090 | 0.180 |
| Strictly Unsupervised | `bearing_envelope_knn_rank` | 0.6073 | 0.6282 | 0.5876 | 0.465 | 0.090 | 0.190 |
| Strictly Unsupervised | `envelope_dilated_fusion_ensemble` | 0.6019 | 0.6120 | 0.5921 | 0.430 | 0.090 | 0.170 |
| Strictly Unsupervised | `hybrid_rank_fusion_ensemble` | 0.5973 | 0.6321 | 0.5661 | 0.538 | 0.090 | 0.330 |
| Strictly Unsupervised | `multiscale_dilated_ae_rank` | 0.5706 | 0.5435 | 0.6006 | 0.378 | 0.090 | 0.160 |
| Strictly Unsupervised | `freqwise_3way_fusion_ensemble` | 0.5699 | 0.6070 | 0.5371 | 0.384 | 0.090 | 0.180 |
| Strictly Unsupervised | `freqwise_2way_fusion_ensemble` | 0.5652 | 0.6058 | 0.5297 | 0.343 | 0.090 | 0.160 |
| Strictly Unsupervised | `arcface_attr_mahalanobis` | 0.5275 | 0.5410 | 0.5147 | 0.573 | 0.100 | 0.570 |
| Strictly Unsupervised | `freqwise_envelope_knn_rank` | 0.4900 | 0.4771 | 0.5037 | 0.294 | 0.090 | 0.160 |

All three added models met the 0.1 calibration-FPR constraint. However,
frequency-wise envelope k-NN scored Ω 0.4900. The three-way and two-way
fusions scored Ω 0.5699 and 0.5652. The transient-AE component raised Ω by
0.0047 versus the two-way ablation, but both remained below the earlier
`logmel_envelope_2model_fusion` result (Ω 0.6332). That previous fusion remains
0.0075 below the user-provided Dis BEATs reference Ω 0.6407. These results do
not establish a matched-protocol comparison or outperformance.

The run writes to a new directory and leaves earlier outputs unchanged:
[benchmark table](outputs/comparative_study_freqwise_fusion_extension/benchmark_table.md),
[CSV export](outputs/comparative_study_freqwise_fusion_extension/benchmark.csv),
[full metrics](outputs/comparative_study_freqwise_fusion_extension/metrics.json),
and [per-file scores](outputs/comparative_study_freqwise_fusion_extension/per_file_scores.csv).
The 11 checkpoints are in
[`outputs/comparative_study_freqwise_fusion_extension/checkpoints/`](outputs/comparative_study_freqwise_fusion_extension/checkpoints/).

Run this extension with:

```powershell
python comparative_study.py --device cuda --output-dir outputs/comparative_study_freqwise_fusion_extension
```

## Full-envelope fusion alias

The requested `freqwise_logmel_full_envelope_fusion` is the same two-view
blend already evaluated as `logmel_envelope_2model_fusion`: 0.65
`freqwise_logmel_knn_rank` plus 0.35 `bearing_envelope_knn_rank`. The new
name is recorded as an explicit alias, not a distinct architecture. Both
reports use normal-only rank calibration and have identical metrics:

| Model | DCASE Ω | ROC AUC | pAUC@0.1 | Calibration FPR | Test FPR |
|---|---:|---:|---:|---:|---:|
| `logmel_envelope_2model_fusion` | 0.6332 | 0.6563 | 0.6117 | 0.090 | 0.170 |
| `freqwise_logmel_full_envelope_fusion` | 0.6332 | 0.6563 | 0.6117 | 0.090 | 0.170 |

This leaves existing result files intact and adds the explicit alias in a
separate 12-model output:
[benchmark table](outputs/comparative_study_full_envelope_extension/benchmark_table.md),
[CSV export](outputs/comparative_study_full_envelope_extension/benchmark.csv),
[full metrics](outputs/comparative_study_full_envelope_extension/metrics.json),
and [per-file scores](outputs/comparative_study_full_envelope_extension/per_file_scores.csv).
The alias checkpoint and component checkpoints are in
[`outputs/comparative_study_full_envelope_extension/checkpoints/`](outputs/comparative_study_full_envelope_extension/checkpoints/).

Run this report with:

```powershell
python comparative_study.py --device cuda --output-dir outputs/comparative_study_full_envelope_extension
```

## KMeans pseudo-label learner and three-view fusion

This non-destructive run adds two strictly unsupervised models. KMeans
(`n_clusters=10`, `random_state=42`) fits only the 800 normal fit clips'
L2-normalized 640-dimensional log-mel features. A `640 -> 256 -> 64 -> 10`
MLP learns the resulting pseudo-labels using cross-entropy, AdamW
(`weight_decay=0.0001`), and Gaussian feature noise (standard deviation
0.01). L2-normalized 64-dimensional embeddings are scored by cosine k-NN
against normal fit embeddings. Normal validation clips support early
stopping; no anomaly labels are used before final test evaluation.

`merl_beater_3model_fusion` combines calibrated normal-rank scores from
frequency-wise log-mel k-NN (0.50), envelope k-NN (0.30), and the
pseudo-label model (0.20). It excludes ArcFace and the dilated autoencoder.
Both models met the calibration FPR cap with 0.09 on 100 normal calibration
clips. Results below follow Ω, then pAUC, descending:

| Model | DCASE Ω | ROC AUC | pAUC@0.1 | F1 | Calibration FPR | Test FPR |
|---|---:|---:|---:|---:|---:|---:|
| `merl_beater_3model_fusion` | 0.6242 | 0.6510 | 0.5995 | 0.509 | 0.090 | 0.230 |
| `kmeans_pseudolabel_mlp_knn_rank` | 0.5872 | 0.6176 | 0.5596 | 0.471 | 0.090 | 0.170 |

The three-view fusion did not exceed `logmel_envelope_2model_fusion`
(Ω 0.6332). The experiment name does not assert MERL outperformance; results
are not from a matched-protocol comparison.

The full 14-new-model report retains all earlier runs and sorts rows by paradigm,
Ω, and pAUC:
[benchmark table](outputs/comparative_study_pseudolabel_extension/benchmark_table.md),
[CSV export](outputs/comparative_study_pseudolabel_extension/benchmark.csv),
[full metrics](outputs/comparative_study_pseudolabel_extension/metrics.json),
and [per-file scores](outputs/comparative_study_pseudolabel_extension/per_file_scores.csv).
The two new model checkpoints are in
[`outputs/comparative_study_pseudolabel_extension/checkpoints/`](outputs/comparative_study_pseudolabel_extension/checkpoints/).

Run this extension with:

```powershell
python comparative_study.py --device cuda --output-dir outputs/comparative_study_pseudolabel_extension
```
