# Local bearing anomaly detection

This project provides separate supervised and unsupervised workflows for
bearing anomaly detection from log-mel audio spectrograms. The supervised
classifier uses labeled anomaly examples; the unsupervised autoencoder learns
only from normal training recordings. Each workflow has separate commands,
checkpoints, and result files.

## Setup

From this folder, create and activate a virtual environment, then install the
dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install --upgrade --index-url https://download.pytorch.org/whl/cu128 "torch==2.11.0+cu128"
```

The second command installs the CUDA 12.8 PyTorch build for NVIDIA GPUs
(including the RTX 50 series). Ensure a recent NVIDIA driver is installed.
To verify it, run `python gpu_check.py`; this project has been tested with
PyTorch 2.11.0+cu128 on an RTX 5060 Laptop GPU.

The default data layout is:

```text
bearing/
  train/   # normal WAV files
  test/    # WAV names include _normal_ or _anomaly_
```

## Train and evaluate

```powershell
python bearing_anomaly.py train
```

To compare classifier and score-normalization strategies using standardized
partial ROC AUC in the low-false-positive region, use:

```powershell
python bearing_anomaly.py compare --device cuda
```

The comparison uses stratified folds drawn only from the calibration partition;
the final evaluation partition remains untouched. Candidates include the small
MLP with and without the extra normal training clips, the larger MLP, and an
RBF support-vector machine. Raw and k-nearest-normal-distance-adjusted scores
are both tested, then converted to empirical ranks against normal clips in each
fold's threshold-calibration subset. The comparison also tests a small-model
candidate that concatenates the log-mel summary with mean and standard
deviation embeddings from the locally available convolutional autoencoder
before distance scoring. Its two feature blocks are standardized
and balanced so the larger log-mel block does not overwhelm the latent block.
Separate normal-score references are maintained for source and target domains
when available, with the pooled reference as a fallback. The MLP and distance
adjustment run on the selected device; SVM fitting runs locally on CPU.

This local ensemble uses the saved autoencoder checkpoint at
`outputs/bearing_autoencoder.pt`; set `--autoencoder-checkpoint` to override
its path. It is an in-domain autoencoder representation, not a BEATs or EAT
foundation-model embedding. Those pretrained models are not included in the
workspace.

For paired near/far stereo recordings, train the dual-channel candidate with:

```powershell
python bearing_anomaly.py train --architecture small_dual_channel_normal_rank --data-dir path\to\stereo-bearing
```

The candidate requires exactly two channels in every WAV, with channel 1
(`ch01`) near-field and channel 2 (`ch02`) far-field. It builds separate
640-dimensional log-mel summaries and trains the MLP on
`[near, near - far]` (1280 inputs), then applies the same empirical normal-rank
calibration and thresholding as the mono model. Prediction with its checkpoint
also requires two-channel WAVs in the same channel order. Mono data cannot
measure this candidate; the existing mono baseline remains unchanged.

The comparison reports standardized partial ROC AUC with maximum FPR 0.1, and
selects the best strategy by mean fold harmonic mean (F1). Larger models must
improve F1 in at least 80% of folds and improve mean F1 to qualify; a
structured-pruned candidate is tested only if the larger MLP qualifies, and is
retained only if its improvement survives. pAUC remains a reported secondary
ranking metric. The winning candidate is retrained and evaluated on the
reserved holdout. Operating thresholds are independently calibrated per
domain to maximize recall while keeping the empirical calibration-normal FPR
strictly below `--maximum-false-positive-rate` (default 0.1). This empirical
calibration constraint is not a guarantee for future data. Partial AUC measures
score ranking over the low-FPR region; it is not optimized by a single
operating threshold.

The VS Code task **Train Bearing Anomaly Detector** explicitly requests CUDA.
The CLI defaults to `--device auto`, which uses CUDA when available; use
`--device cuda` to require a GPU (it errors rather than silently falling back),
or `--device cpu` to force CPU execution.

The default run uses normal clips from `bearing/train`. It splits labeled files
in `bearing/test` into a calibration subset and a held-out evaluation subset.
Some calibration clips train the classifier; a separate calibration portion
provides the normal-score reference and operating threshold. The default
`small_normal_rank` architecture maps scores to empirical normal-validation
ranks before thresholding. Domain-specific references and thresholds are used
when calibration normals from that domain are present; otherwise the pooled
normal reference and threshold are used. Threshold selection uses calibration
labels only; held-out evaluation labels do not affect the model, normalization,
or threshold. Set `--maximum-false-positive-rate` to change the strict
calibration FPR cap.

When `compare` selects the autoencoder feature-stack candidate, the saved
checkpoint contains its encoder and normalization values so prediction applies
the same feature transform locally.

The report includes thresholded metrics (accuracy, balanced accuracy,
precision, recall/sensitivity, specificity, negative predictive value,
false-positive and false-negative rates, F1, F2, the precision-recall harmonic
mean, Matthews correlation coefficient, and confusion-matrix counts) as well
as ROC AUC, standardized partial ROC AUC at FPR <= 0.1, and average precision
(PR AUC). The harmonic mean of precision and recall is mathematically F1, so
those two values should agree apart from rounding. AUC metrics evaluate score
ranking and do not depend on the selected decision threshold. Metrics are
reported for both threshold-validation and held-out evaluation sets and may
differ because of sampling variation. The calibration FPR cap is empirical,
not a guarantee for future recordings. This is a supervised detector because
anomaly examples from the calibration split are used during training. Set
`--seed` to reproduce a run.

The trained model and evaluation artifacts are saved under `outputs/`:

- `bearing_classifier.pt` — model weights, normalization values, normal-rank
  references, and calibrated thresholds
- `autoencoder_feature_stack_candidate/` — separately trained ensemble
  checkpoint and held-out metrics for the raw-plus-autoencoder KNN experiment
- `metrics.json` — thresholded metrics and score-based ROC/pAUC/PR AUC for
  threshold-validation and held-out evaluation sets
- `scores.csv` — per-file anomaly scores, predictions, and split assignments
- `model_comparison.json` — cross-validation results for each model candidate
- `cross_validation_false_positives.csv` — normal validation clips flagged by
  each candidate, with their scores and fold thresholds
- `false_positive_review.csv` — held-out and threshold-validation normal clips
  sorted by distance above/below the decision threshold
- `unsupervised/` — separate normal-only autoencoder checkpoint, metrics, and
  per-file test scores

Use `--data-dir`, `--output-dir`, `--epochs`, or `--evaluation-fraction` to
override defaults.

## Separate unsupervised detector

Train a convolutional autoencoder using only normal recordings in `bearing/train`:

```powershell
python bearing_anomaly.py unsupervised-train --device cuda
```

The trainer splits those normal-only recordings into fit, early-stopping, and
threshold-calibration partitions. Anomaly labels are not used for fitting,
early stopping, normalization, or threshold selection. It sets an operating
threshold from normal reconstruction errors, with a default strict calibration
false-positive-rate cap of 0.1. It applies a domain-specific threshold only
when that domain has at least 20 calibration recordings; otherwise it uses the
pooled threshold.

The labeled `bearing/test` set is read only after training and threshold
calibration, for final evaluation metrics. This baseline does not replace or
modify the supervised workflow. Its checkpoint, metrics, and per-file scores
are saved under `outputs/unsupervised/`.

Score new recordings with the separate checkpoint:

```powershell
python bearing_anomaly.py unsupervised-predict --device cuda --checkpoint outputs/unsupervised/bearing_unsupervised_autoencoder.pt path\to\recording.wav
```

The anomaly score is mean squared spectrogram reconstruction error, not a
probability. See [results.md](results.md) for the recorded results of every
evaluated model.

## Full comparative study

Run the four-model unsupervised benchmark alongside the preserved historical
oracle results:

```powershell
python comparative_study.py --device cuda
```

The runner uses the existing mono log-mel loader, summary features, normal-rank
scoring, and metric implementation. It writes to a new
`outputs/comparative_study/` directory and refuses to overwrite a non-empty
destination. Historical checkpoints and metric files are read-only inputs.

The new models are:

- `bearing_envelope_knn_rank` — high-frequency Hilbert envelope modulation
  features with cosine k-NN
- `arcface_attr_mahalanobis` — normal-only ArcFace training from filename
  metadata, followed by cluster-wise Ledoit-Wolf scoring
- `multiscale_dilated_ae_rank` — frame-level dilated convolutional
  autoencoder with L1 and spectral-convergence loss
- `hybrid_rank_fusion_ensemble` — equal-weight fusion of three calibrated
  normal-rank scores

The ensemble's `small_knn_normal_rank` component is fit separately on normal
training clips. It does not reuse the historical supervised k-NN classifier.
All four models use an 80/10/10 split of `bearing/train` for fitting,
early-stopping, and normal-only rank/threshold calibration. The runner reads
test labels only after fitting and calibration. Its new-model threshold FPR
must be at or below 0.1 on that normal calibration partition.

The report adds DCASE Ω, defined here as the harmonic mean of ROC AUC and
standardized pAUC at FPR <= 0.1. The output includes a paradigm-grouped,
Ω/pAUC-sorted `benchmark.csv`, `benchmark_table.md`, per-file scores, metrics,
and new checkpoints. Historical and new rows retain their evaluation basis;
cross-validation and held-out results are not directly comparable. No MERL
result is present in the repository, so this benchmark does not claim
outperformance over MERL.

## Non-destructive unsupervised extension

Run the six-model comparison, including the standalone log-mel scorer and the
ArcFace-free envelope/dilated/log-mel rank fusion:

```powershell
python comparative_study.py --device cuda --output-dir outputs/comparative_study_extension
```

This re-evaluates all six unsupervised methods into a separate directory.
Existing `outputs/comparative_study/` results remain unchanged. The new fusion
uses fixed weights of 0.45 for envelope k-NN, 0.35 for the dilated
autoencoder, and 0.20 for log-mel k-NN. Its threshold is calibrated on normal
clips only. The extension's CSV and Markdown table include historical rows
and all six unsupervised results, grouped by paradigm and sorted by Ω and
pAUC descending.

## Frequency-wise and two-model extension

Run the eight-model comparison in another new directory:

```powershell
python comparative_study.py --device cuda --output-dir outputs/comparative_study_freqwise_extension
```

`freqwise_logmel_knn_rank` splits each 640-dimensional log-mel summary into
eight contiguous 80-dimensional bands. It L2-normalizes each band, scores
cosine k-NN distances against normal fit clips, and aggregates the band
scores with temperature-scaled log-mean-exp before normal-rank calibration.
`logmel_envelope_2model_fusion` blends only frequency-wise log-mel k-NN
(0.65) and envelope k-NN (0.35), then calibrates its threshold on normal
calibration ranks. It excludes both the dilated autoencoder and ArcFace.

The two-model fusion scored Ω 0.6332 and pAUC 0.6117, with calibration FPR
0.09 and held-out FPR 0.17. This is 0.0075 below the user-provided MERL
reference Ω 0.6407; the benchmark does not establish a matched-protocol
comparison. The new CSV and Markdown table retain historical rows, group by
paradigm, and sort by Ω and pAUC descending.

## Frequency-wise envelope fusion ablation

Run the eleven-model comparison in a separate output directory:

```powershell
python comparative_study.py --device cuda --output-dir outputs/comparative_study_freqwise_fusion_extension
```

`freqwise_envelope_knn_rank` splits the 128-bin Hilbert-envelope modulation
summary into eight 16-feature chunks, L2-normalizes each chunk, and scores
cosine k-NN distances against normal fit clips. It combines chunk scores
with temperature-scaled log-mean-exp and applies normal-rank calibration.
The benchmark also evaluates `freqwise_3way_fusion_ensemble` with weights
0.55 frequency-wise log-mel k-NN, 0.35 frequency-wise envelope k-NN, and
0.10 dilated AE. `freqwise_2way_fusion_ensemble` uses 0.60 frequency-wise
log-mel k-NN and 0.40 frequency-wise envelope k-NN. Both thresholds use
normal-only calibration ranks.

The new envelope scorer reached Ω 0.4900. The three-way and two-way fusions
reached Ω 0.5699 and 0.5652. They did not beat existing
`logmel_envelope_2model_fusion` (Ω 0.6332). The requested Dis BEATs reference
is Ω 0.6407, so the existing fusion remains 0.0075 below it. All three added
models had calibration FPR 0.09; their held-out FPR ranged from 0.16 to 0.18.

The new benchmark output retains prior results and writes its 24-row,
paradigm-grouped Ω/pAUC-sorted CSV, Markdown table, metrics, and checkpoints
under `outputs/comparative_study_freqwise_fusion_extension/`.

## Full-envelope fusion name

The requested `freqwise_logmel_full_envelope_fusion` uses 0.65
`freqwise_logmel_knn_rank` plus 0.35 `bearing_envelope_knn_rank`, with a
normal-only recalibrated threshold. The existing
`logmel_envelope_2model_fusion` already uses these exact components and
weights. The new name is an explicit alias, not a different model; both
entries scored Ω 0.6332 and pAUC 0.6117, with calibration FPR 0.09.

The alias is recorded in a separate 12-model benchmark output. Prior results
remain unchanged:

```powershell
python comparative_study.py --device cuda --output-dir outputs/comparative_study_full_envelope_extension
```

See `outputs/comparative_study_full_envelope_extension/benchmark.csv` and
`benchmark_table.md` for the grouped, Ω/pAUC-sorted comparison.

## KMeans pseudo-label extension

Run the fourteen-new-model comparison, including the normal-only KMeans
pseudo-attribute learner and its three-view fusion, into a separate directory:

```powershell
python comparative_study.py --device cuda --output-dir outputs/comparative_study_pseudolabel_extension
```

KMeans uses only L2-normalized 640-dimensional features from normal fit clips.
The `640 -> 256 -> 64 -> 10` MLP learns those ten pseudo-labels with
cross-entropy, AdamW weight decay, and mild Gaussian feature noise. Its
L2-normalized 64-dimensional embeddings are scored by cosine k-NN against
normal fit embeddings. Normal validation clips drive early stopping, and
normal calibration ranks set the threshold. Test labels are read only for
final evaluation.

`merl_beater_3model_fusion` blends frequency-wise log-mel k-NN (0.50), full
envelope k-NN (0.30), and the KMeans pseudo-label scorer (0.20). It excludes
the dilated autoencoder and ArcFace. Calibration FPR was 0.09 for both new
models. The pseudo-label scorer reached Ω 0.5872; the fusion reached Ω 0.6242
and pAUC 0.5995. The existing two-model log-mel/envelope blend remains higher
at Ω 0.6332. The name `merl_beater` describes the experiment goal, not a claim
that it beats MERL; the comparison is not protocol-matched.

The new output directory preserves earlier runs and contains the complete
paradigm-grouped, Ω/pAUC-sorted table, CSV, metrics, per-file scores, and
checkpoints:
[`outputs/comparative_study_pseudolabel_extension/`](outputs/comparative_study_pseudolabel_extension/).

## Score new recordings

```powershell
python bearing_anomaly.py predict --device cuda --checkpoint outputs/bearing_classifier.pt path\to\recording.wav
```

Predictions are printed as JSON lines; rank-normalized models emit an
`anomaly_score` with `score_kind: empirical normal-validation rank` rather than
a calibrated probability. `--device auto` runs on CUDA when
available and otherwise falls back to CPU. With `--device cuda`, it requires
CUDA and reports an error rather than falling back. The detector applies the
threshold calibrated under the configured maximum-FPR constraint.
