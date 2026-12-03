from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import butter, hilbert, resample_poly, sosfiltfilt
from sklearn.cluster import KMeans
from sklearn.covariance import LedoitWolf
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

import bearing_anomaly as existing


MIN_DOMAIN_CALIBRATION_CLIPS = 20
ENVELOPE_BINS = 128
ENVELOPE_HIGH_FREQUENCY = 7_500.0
ENVELOPE_LOW_FREQUENCY = 2_000.0
FREQWISE_BAND_COUNT = 8
FREQWISE_LOGMEANEXP_TEMPERATURE = 5.0
PSEUDO_LABEL_CLUSTER_COUNT = 10
PSEUDO_LABEL_RANDOM_STATE = 42
PSEUDO_LABEL_NOISE_STD = 0.01
PSEUDO_LABEL_WEIGHT_DECAY = 1e-4
NEW_MODEL_NAMES = (
    "bearing_envelope_knn_rank",
    "arcface_attr_mahalanobis",
    "multiscale_dilated_ae_rank",
    "hybrid_rank_fusion_ensemble",
    "logmel_knn_normal_rank",
    "envelope_dilated_fusion_ensemble",
    "freqwise_logmel_knn_rank",
    "logmel_envelope_2model_fusion",
    "freqwise_envelope_knn_rank",
    "freqwise_3way_fusion_ensemble",
    "freqwise_2way_fusion_ensemble",
    "freqwise_logmel_full_envelope_fusion",
    "kmeans_pseudolabel_mlp_knn_rank",
    "merl_beater_3model_fusion",
)
ENVELOPE_DILATED_FUSION_WEIGHTS = {
    "bearing_envelope_knn_rank": 0.45,
    "multiscale_dilated_ae_rank": 0.35,
    "logmel_knn_normal_rank": 0.20,
}
LOGMEL_ENVELOPE_FUSION_WEIGHTS = {
    "freqwise_logmel_knn_rank": 0.65,
    "bearing_envelope_knn_rank": 0.35,
}
FREQWISE_3WAY_FUSION_WEIGHTS = {
    "freqwise_logmel_knn_rank": 0.55,
    "freqwise_envelope_knn_rank": 0.35,
    "multiscale_dilated_ae_rank": 0.10,
}
FREQWISE_2WAY_FUSION_WEIGHTS = {
    "freqwise_logmel_knn_rank": 0.60,
    "freqwise_envelope_knn_rank": 0.40,
}
PSEUDOLABEL_3MODEL_FUSION_WEIGHTS = {
    "freqwise_logmel_knn_rank": 0.50,
    "bearing_envelope_knn_rank": 0.30,
    "kmeans_pseudolabel_mlp_knn_rank": 0.20,
}


class ArcFaceAttributeLearner(nn.Module):
    def __init__(self, input_dim: int, class_count: int) -> None:
        super().__init__()
        self.hidden = nn.Linear(input_dim, 256)
        self.hidden_norm = nn.LayerNorm(256)
        self.embedding_layer = nn.Linear(256, 64)
        self.class_weights = nn.Parameter(torch.empty(class_count, 64))
        nn.init.xavier_uniform_(self.class_weights)

    def embedding(self, values: torch.Tensor) -> torch.Tensor:
        values = F.gelu(self.hidden_norm(self.hidden(values)))
        return F.normalize(self.embedding_layer(values), dim=1)

    def margin_logits(
        self, values: torch.Tensor, class_indices: torch.Tensor
    ) -> torch.Tensor:
        cosine = F.linear(
            self.embedding(values), F.normalize(self.class_weights, dim=1)
        ).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
        margin = 0.3
        scale = 30.0
        sine = torch.sqrt((1.0 - cosine.square()).clamp_min(1e-7))
        target_cosine = cosine * math.cos(margin) - sine * math.sin(margin)
        targets = F.one_hot(class_indices, num_classes=self.class_weights.shape[0])
        return scale * torch.where(targets.bool(), target_cosine, cosine)


class MultiscaleDilatedAutoencoder(nn.Module):
    def __init__(self, mel_channels: int = existing.N_MELS) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(mel_channels, 32, kernel_size=5, padding=2, dilation=1),
            nn.GELU(),
            nn.Conv1d(32, 16, kernel_size=5, padding=4, dilation=2),
            nn.GELU(),
            nn.Conv1d(16, 8, kernel_size=5, padding=8, dilation=4),
            nn.GELU(),
        )
        self.decoder = nn.Sequential(
            nn.Conv1d(8, 16, kernel_size=5, padding=8, dilation=4),
            nn.GELU(),
            nn.Conv1d(16, 32, kernel_size=5, padding=4, dilation=2),
            nn.GELU(),
            nn.Conv1d(32, mel_channels, kernel_size=5, padding=2, dilation=1),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(values))


class KMeansPseudoLabelMLP(nn.Module):
    def __init__(self, input_dim: int, class_count: int) -> None:
        super().__init__()
        self.hidden = nn.Linear(input_dim, 256)
        self.embedding_layer = nn.Linear(256, 64)
        self.classifier = nn.Linear(64, class_count)

    def embedding(self, values: torch.Tensor) -> torch.Tensor:
        hidden = F.gelu(self.hidden(values))
        embedding = F.gelu(self.embedding_layer(hidden))
        return F.normalize(embedding, dim=1)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.embedding(values))


def _domain_strata(paths: list[Path], test_fraction: float) -> np.ndarray | None:
    domains = np.asarray([existing._domain(path) or "all" for path in paths])
    _, counts = np.unique(domains, return_counts=True)
    test_count = int(np.ceil(len(paths) * test_fraction))
    train_count = len(paths) - test_count
    if (
        len(counts) > 1
        and counts.min() >= 2
        and test_count >= len(counts)
        and train_count >= len(counts)
    ):
        return domains
    return None


def _split_normal_paths(
    paths: list[Path], seed: int
) -> tuple[list[Path], list[Path], list[Path]]:
    if len(paths) < 30:
        raise ValueError(
            "The normal-only train directory must contain at least 30 WAV files."
        )
    fit_indices, holdout_indices = train_test_split(
        np.arange(len(paths)),
        test_size=0.2,
        random_state=seed,
        stratify=_domain_strata(paths, 0.2),
    )
    holdout_paths = [paths[index] for index in holdout_indices]
    validation_indices, calibration_indices = train_test_split(
        np.arange(len(holdout_paths)),
        test_size=0.5,
        random_state=seed,
        stratify=_domain_strata(holdout_paths, 0.5),
    )
    return (
        [paths[index] for index in fit_indices],
        [holdout_paths[index] for index in validation_indices],
        [holdout_paths[index] for index in calibration_indices],
    )


def _load_normalized_mel(
    paths: list[Path], mean: np.ndarray, std: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    raw = existing.load_features(paths)[:, None, :, :]
    normalized = existing._normalize(raw, mean, std)
    summary = existing._summarize_spectrograms(normalized)
    return normalized, summary


def _l2_normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, 1e-12)


def _metadata_cluster(path: Path) -> str:
    name = path.stem.lower()
    section_match = re.search(r"(?:^|_)section_(\d+)(?:_|$)", name)
    section = section_match.group(1) if section_match else "unknown"
    domain = existing._domain(path) or "unknown"
    tags = re.findall(r"(?:^|_)(?:attribute|attr)_([a-z0-9-]+)", name)
    return f"section={section}|domain={domain}|tags={','.join(tags) or 'none'}"


def _envelope_spectrum(
    paths: list[Path],
    low_frequency: float = ENVELOPE_LOW_FREQUENCY,
    high_frequency: float = ENVELOPE_HIGH_FREQUENCY,
) -> np.ndarray:
    features: list[np.ndarray] = []
    target_rate = existing.SAMPLE_RATE
    for path in paths:
        waveform, sample_rate = sf.read(
            path, dtype="float32", always_2d=True
        )
        if waveform.shape[1] != 1:
            raise ValueError(
                f"The envelope benchmark requires mono WAV files; {path} has {waveform.shape[1]} channels."
            )
        mono = waveform[:, 0]
        if sample_rate != target_rate:
            divisor = np.gcd(sample_rate, target_rate)
            mono = resample_poly(
                mono, target_rate // divisor, sample_rate // divisor
            ).astype(np.float32)
        upper_frequency = min(high_frequency, target_rate / 2.0 - 1.0)
        if low_frequency <= 0 or low_frequency >= upper_frequency:
            raise ValueError("Envelope bandpass frequencies are invalid.")
        filters = butter(
            4,
            [low_frequency, upper_frequency],
            btype="bandpass",
            fs=target_rate,
            output="sos",
        )
        filtered = sosfiltfilt(filters, mono)
        envelope = np.abs(hilbert(filtered))
        envelope -= envelope.mean()
        spectrum = np.abs(np.fft.rfft(envelope)) / max(1, len(envelope))
        frequencies = np.fft.rfftfreq(len(envelope), d=1.0 / target_rate)
        modulation_bins = np.linspace(0.0, 1_000.0, ENVELOPE_BINS)
        summary = np.log1p(np.interp(modulation_bins, frequencies, spectrum))
        summary[0] = 0.0
        features.append(summary.astype(np.float32))
    if not features:
        raise ValueError("No audio paths were supplied for envelope extraction.")
    return np.stack(features)


def _cosine_knn_scores(
    reference: np.ndarray, queries: np.ndarray, neighbors: int
) -> np.ndarray:
    if len(reference) < 2:
        raise ValueError("kNN scoring requires at least two normal fit clips.")
    estimator = NearestNeighbors(
        n_neighbors=min(neighbors, len(reference)), metric="cosine"
    )
    estimator.fit(reference)
    distances, _ = estimator.kneighbors(queries)
    return distances.mean(axis=1).astype(np.float64)


def _frequencywise_bands(
    features: np.ndarray, band_count: int = FREQWISE_BAND_COUNT
) -> np.ndarray:
    if features.ndim != 2 or features.shape[1] % band_count != 0:
        raise ValueError(
            "Frequency-wise features must be 2D with width divisible by band count."
        )
    bands = np.split(features, band_count, axis=1)
    return np.stack([_l2_normalize(band) for band in bands], axis=1)


def _frequencywise_cosine_knn_scores(
    reference_bands: np.ndarray,
    query_bands: np.ndarray,
    neighbors: int,
    temperature: float = FREQWISE_LOGMEANEXP_TEMPERATURE,
) -> np.ndarray:
    if reference_bands.ndim != 3 or query_bands.ndim != 3:
        raise ValueError("Frequency-wise k-NN inputs must be 3D band arrays.")
    if reference_bands.shape[1:] != query_bands.shape[1:]:
        raise ValueError("Frequency-wise reference and query bands must match.")
    if temperature <= 0:
        raise ValueError("Frequency-wise log-mean-exp temperature must be positive.")
    per_band_scores = np.stack(
        [
            _cosine_knn_scores(
                reference_bands[:, band_index, :],
                query_bands[:, band_index, :],
                neighbors,
            )
            for band_index in range(reference_bands.shape[1])
        ],
        axis=1,
    )
    maximum = per_band_scores.max(axis=1)
    return (
        maximum
        + np.log(
            np.exp(
                temperature * (per_band_scores - maximum[:, None])
            ).mean(axis=1)
        )
        / temperature
    )


def _rank_scores(
    calibration_paths: list[Path],
    calibration_raw_scores: np.ndarray,
    query_paths: list[Path],
    query_raw_scores: np.ndarray,
    maximum_false_positive_rate: float,
) -> dict[str, object]:
    overall_reference = np.sort(calibration_raw_scores.astype(np.float64))
    references_by_domain: dict[str, np.ndarray] = {}
    for domain in ("source", "target"):
        mask = np.asarray(
            [existing._domain(path) == domain for path in calibration_paths]
        )
        if int(mask.sum()) >= MIN_DOMAIN_CALIBRATION_CLIPS:
            references_by_domain[domain] = np.sort(
                calibration_raw_scores[mask].astype(np.float64)
            )
    calibration_ranks = existing._normal_rank_scores(
        calibration_raw_scores,
        calibration_paths,
        overall_reference,
        references_by_domain,
    )
    query_ranks = existing._normal_rank_scores(
        query_raw_scores,
        query_paths,
        overall_reference,
        references_by_domain,
    )
    pooled_threshold = existing._maximum_fpr_threshold(
        calibration_ranks, maximum_false_positive_rate
    )
    thresholds_by_domain: dict[str, float] = {}
    for domain in ("source", "target"):
        mask = np.asarray(
            [existing._domain(path) == domain for path in calibration_paths]
        )
        if int(mask.sum()) >= MIN_DOMAIN_CALIBRATION_CLIPS:
            thresholds_by_domain[domain] = existing._maximum_fpr_threshold(
                calibration_ranks[mask], maximum_false_positive_rate
            )
    calibration_thresholds = np.asarray(
        [
            thresholds_by_domain.get(existing._domain(path), pooled_threshold)
            for path in calibration_paths
        ],
        dtype=np.float64,
    )
    calibration_fpr = float(
        np.count_nonzero(calibration_ranks >= calibration_thresholds)
        / len(calibration_paths)
    )
    return {
        "calibration_ranks": calibration_ranks,
        "query_ranks": query_ranks,
        "pooled_threshold": pooled_threshold,
        "thresholds_by_domain": thresholds_by_domain,
        "overall_reference": overall_reference,
        "references_by_domain": references_by_domain,
        "calibration_false_positives": int(
            np.count_nonzero(calibration_ranks >= calibration_thresholds)
        ),
        "calibration_false_positive_rate": calibration_fpr,
    }


def _threshold_for_paths(
    paths: list[Path], pooled: float, by_domain: dict[str, float]
) -> np.ndarray:
    return np.asarray(
        [by_domain.get(existing._domain(path), pooled) for path in paths],
        dtype=np.float64,
    )


def _weighted_rank_fusion(
    component_weights: dict[str, float],
    feature_rows: dict[str, dict[str, np.ndarray]],
    calibration_paths: list[Path],
    test_paths: list[Path],
    maximum_false_positive_rate: float,
) -> dict[str, object]:
    if any(weight < 0 for weight in component_weights.values()) or not math.isclose(
        sum(component_weights.values()), 1.0
    ):
        raise ValueError("Rank-fusion weights must be non-negative and sum to 1.")
    calibration_scores = sum(
        weight * feature_rows[name]["calibration_scores"]
        for name, weight in component_weights.items()
    )
    test_scores = sum(
        weight * feature_rows[name]["test_scores"]
        for name, weight in component_weights.items()
    )
    pooled_threshold = existing._maximum_fpr_threshold(
        calibration_scores, maximum_false_positive_rate
    )
    thresholds_by_domain: dict[str, float] = {}
    for domain in ("source", "target"):
        mask = np.asarray(
            [existing._domain(path) == domain for path in calibration_paths]
        )
        if int(mask.sum()) >= MIN_DOMAIN_CALIBRATION_CLIPS:
            thresholds_by_domain[domain] = existing._maximum_fpr_threshold(
                calibration_scores[mask], maximum_false_positive_rate
            )
    calibration_thresholds = _threshold_for_paths(
        calibration_paths, pooled_threshold, thresholds_by_domain
    )
    false_positives = int(
        np.count_nonzero(calibration_scores >= calibration_thresholds)
    )
    calibration_false_positive_rate = false_positives / len(calibration_paths)
    if calibration_false_positive_rate > maximum_false_positive_rate:
        raise RuntimeError(
            "Weighted fusion calibration exceeded the maximum false-positive rate."
        )
    return {
        "calibration_scores": calibration_scores,
        "test_scores": test_scores,
        "pooled_threshold": pooled_threshold,
        "thresholds_by_domain": thresholds_by_domain,
        "calibration_false_positives": false_positives,
        "calibration_false_positive_rate": calibration_false_positive_rate,
        "test_thresholds": _threshold_for_paths(
            test_paths, pooled_threshold, thresholds_by_domain
        ),
    }


def _arcface_loss(
    logits: torch.Tensor, class_indices: torch.Tensor
) -> torch.Tensor:
    return F.cross_entropy(logits, class_indices)


def _fit_arcface(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    validation_features: np.ndarray,
    validation_labels: np.ndarray,
    class_count: int,
    device: torch.device,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    patience: int,
    seed: int,
) -> tuple[ArcFaceAttributeLearner, list[dict[str, float | int]], int]:
    if class_count < 2:
        raise ValueError(
            "ArcFace requires at least two distinct normal-operation metadata clusters."
        )
    class_counts = np.bincount(train_labels, minlength=class_count)
    if np.any(class_counts == 0):
        raise ValueError("Each ArcFace metadata class needs normal fit clips.")
    sample_weights = torch.from_numpy(
        (1.0 / class_counts[train_labels]).astype(np.float64)
    )
    sampler = WeightedRandomSampler(
        sample_weights,
        num_samples=len(train_labels),
        replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(train_features.astype(np.float32)),
            torch.from_numpy(train_labels.astype(np.int64)),
        ),
        batch_size=batch_size,
        sampler=sampler,
    )
    model = ArcFaceAttributeLearner(train_features.shape[1], class_count).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    validation_tensor = torch.from_numpy(validation_features.astype(np.float32)).to(
        device
    )
    validation_labels_tensor = torch.from_numpy(
        validation_labels.astype(np.int64)
    ).to(device)
    validation_mask = validation_labels_tensor >= 0
    if not bool(validation_mask.any()):
        raise ValueError("ArcFace validation has no known normal metadata clusters.")
    best_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    stale_epochs = 0
    history: list[dict[str, float | int]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        sample_count = 0
        for features, labels in loader:
            features = features.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = _arcface_loss(model.margin_logits(features, labels), labels)
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.item()) * len(labels)
            sample_count += len(labels)
        model.eval()
        with torch.no_grad():
            validation_logits = model.margin_logits(
                validation_tensor[validation_mask],
                validation_labels_tensor[validation_mask],
            )
            validation_loss = float(
                _arcface_loss(
                    validation_logits, validation_labels_tensor[validation_mask]
                ).item()
            )
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss_sum / sample_count,
                "validation_loss": validation_loss,
            }
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break
    if best_state is None:
        raise RuntimeError("ArcFace training did not produce a checkpoint.")
    model.load_state_dict(best_state)
    model.to(device).eval()
    return model, history, best_epoch


def _arcface_embeddings(
    model: ArcFaceAttributeLearner,
    features: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    chunks: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(features), batch_size):
            batch = torch.from_numpy(
                features[start : start + batch_size].astype(np.float32)
            ).to(device)
            chunks.append(model.embedding(batch).cpu().numpy())
    return np.concatenate(chunks).astype(np.float32)


def _fit_pseudolabel_mlp(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    validation_features: np.ndarray,
    validation_labels: np.ndarray,
    class_count: int,
    device: torch.device,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    patience: int,
    seed: int,
) -> tuple[KMeansPseudoLabelMLP, list[dict[str, float | int]], int]:
    if len(train_features) != len(train_labels):
        raise ValueError("Pseudo-label features and targets must have equal length.")
    if len(validation_features) != len(validation_labels):
        raise ValueError("Validation features and pseudo-labels must have equal length.")
    if not np.all((0 <= train_labels) & (train_labels < class_count)):
        raise ValueError("Training pseudo-labels are outside the configured classes.")
    if not np.all((0 <= validation_labels) & (validation_labels < class_count)):
        raise ValueError("Validation pseudo-labels are outside the configured classes.")
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(train_features.astype(np.float32)),
            torch.from_numpy(train_labels.astype(np.int64)),
        ),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    model = KMeansPseudoLabelMLP(
        train_features.shape[1], class_count
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=PSEUDO_LABEL_WEIGHT_DECAY,
    )
    validation_tensor = torch.from_numpy(
        validation_features.astype(np.float32)
    ).to(device)
    validation_labels_tensor = torch.from_numpy(
        validation_labels.astype(np.int64)
    ).to(device)
    best_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    stale_epochs = 0
    history: list[dict[str, float | int]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        sample_count = 0
        for features, labels in loader:
            features = features.to(device)
            labels = labels.to(device)
            noisy_features = (
                features
                + torch.randn_like(features) * PSEUDO_LABEL_NOISE_STD
            )
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(noisy_features), labels)
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.item()) * len(labels)
            sample_count += len(labels)
        model.eval()
        with torch.no_grad():
            validation_loss = float(
                F.cross_entropy(
                    model(validation_tensor), validation_labels_tensor
                ).item()
            )
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss_sum / sample_count,
                "validation_loss": validation_loss,
            }
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break
    if best_state is None:
        raise RuntimeError("Pseudo-label MLP training did not produce a checkpoint.")
    model.load_state_dict(best_state)
    model.to(device).eval()
    return model, history, best_epoch


def _pseudolabel_embeddings(
    model: KMeansPseudoLabelMLP,
    features: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    chunks: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(features), batch_size):
            batch = torch.from_numpy(
                features[start : start + batch_size].astype(np.float32)
            ).to(device)
            chunks.append(model.embedding(batch).cpu().numpy())
    return np.concatenate(chunks).astype(np.float32)


def _fit_mahalanobis(
    embeddings: np.ndarray, paths: list[Path]
) -> tuple[LedoitWolf, dict[str, LedoitWolf]]:
    pooled = LedoitWolf().fit(embeddings)
    clusters: dict[str, list[int]] = {}
    for index, path in enumerate(paths):
        clusters.setdefault(_metadata_cluster(path), []).append(index)
    per_cluster = {
        cluster: LedoitWolf().fit(embeddings[indices])
        for cluster, indices in clusters.items()
        if len(indices) >= 2
    }
    return pooled, per_cluster


def _mahalanobis_scores(
    embeddings: np.ndarray,
    paths: list[Path],
    pooled: LedoitWolf,
    per_cluster: dict[str, LedoitWolf],
) -> np.ndarray:
    scores = np.empty(len(paths), dtype=np.float64)
    for index, (embedding, path) in enumerate(zip(embeddings, paths)):
        estimator = per_cluster.get(_metadata_cluster(path), pooled)
        delta = embedding.astype(np.float64) - estimator.location_
        scores[index] = max(
            0.0, float(delta @ estimator.precision_ @ delta)
        )
    return scores


def _spectral_convergence_loss(
    reconstructed: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    reconstructed_spectrum = torch.fft.rfft(reconstructed, dim=-1)
    target_spectrum = torch.fft.rfft(target, dim=-1)
    numerator = torch.linalg.vector_norm(reconstructed_spectrum - target_spectrum)
    denominator = torch.linalg.vector_norm(target_spectrum).clamp_min(1e-8)
    return numerator / denominator


def _fit_dilated_autoencoder(
    train_frames: np.ndarray,
    validation_frames: np.ndarray,
    device: torch.device,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    patience: int,
    seed: int,
) -> tuple[MultiscaleDilatedAutoencoder, list[dict[str, float | int]], int]:
    loader = DataLoader(
        TensorDataset(torch.from_numpy(train_frames.astype(np.float32))),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    model = MultiscaleDilatedAutoencoder(train_frames.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    validation_tensor = torch.from_numpy(
        validation_frames.astype(np.float32)
    ).to(device)
    best_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    stale_epochs = 0
    history: list[dict[str, float | int]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        sample_count = 0
        for (batch,) in loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            reconstructed = model(batch)
            loss = F.l1_loss(reconstructed, batch) + _spectral_convergence_loss(
                reconstructed, batch
            )
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.item()) * len(batch)
            sample_count += len(batch)
        model.eval()
        with torch.no_grad():
            reconstructed = model(validation_tensor)
            validation_loss = float(
                (
                    F.l1_loss(reconstructed, validation_tensor)
                    + _spectral_convergence_loss(reconstructed, validation_tensor)
                ).item()
            )
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss_sum / sample_count,
                "validation_loss": validation_loss,
            }
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break
    if best_state is None:
        raise RuntimeError("Dilated autoencoder training did not produce a checkpoint.")
    model.load_state_dict(best_state)
    model.to(device).eval()
    return model, history, best_epoch


def _dilated_frame_scores(
    model: MultiscaleDilatedAutoencoder,
    frames: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    scores: list[np.ndarray] = []
    top_frames = max(1, int(math.ceil(frames.shape[2] * 0.1)))
    model.eval()
    with torch.no_grad():
        for start in range(0, len(frames), batch_size):
            batch = torch.from_numpy(
                frames[start : start + batch_size].astype(np.float32)
            ).to(device)
            reconstructed = model(batch)
            frame_errors = (reconstructed - batch).abs().mean(dim=1)
            scores.append(
                frame_errors.topk(top_frames, dim=1).values.mean(dim=1).cpu().numpy()
            )
    return np.concatenate(scores).astype(np.float64)


def _dcase_omega(roc_auc: float | None, pauc: float | None) -> float | None:
    if roc_auc is None or pauc is None:
        return None
    denominator = roc_auc + pauc
    return 0.0 if denominator == 0 else float(2.0 * roc_auc * pauc / denominator)


def _evaluate_rank_scores(
    labels: np.ndarray, scores: np.ndarray, thresholds: np.ndarray
) -> dict[str, object]:
    predictions = (scores >= thresholds).astype(np.int64)
    metrics = existing._metrics(labels, predictions, scores)
    metrics["dcase_harmonic_mean_omega"] = _dcase_omega(
        metrics["roc_auc"], metrics["partial_roc_auc_fpr_0_1"]
    )
    return metrics


def _benchmark_row(
    paradigm: str, model: str, basis: str, metrics: dict[str, object]
) -> dict[str, object]:
    roc_auc = metrics.get("roc_auc")
    pauc = metrics.get("partial_roc_auc_fpr_0_1")
    return {
        "paradigm": paradigm,
        "model": model,
        "evaluation_basis": basis,
        "dcase_omega": _dcase_omega(roc_auc, pauc),
        "roc_auc": roc_auc,
        "pauc_fpr_0_1": pauc,
        "f1": metrics.get("f1"),
        "precision": metrics.get("precision"),
        "recall": metrics.get("recall"),
        "specificity": metrics.get("specificity"),
        "false_positives": metrics.get("false_positives"),
        "false_negatives": metrics.get("false_negatives"),
        "samples": metrics.get("samples"),
    }


def _historical_benchmark_rows(repository: Path) -> list[dict[str, object]]:
    output_dir = repository / "outputs"
    comparison_path = output_dir / "model_comparison.json"
    if not comparison_path.is_file():
        raise FileNotFoundError(f"Historical benchmark is missing: {comparison_path}")
    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    rows: list[dict[str, object]] = []
    names = {
        "small_calibration_only": "Small MLP, calibration examples only",
        "small_calibration_only_knn": "Small MLP, calibration only + kNN",
        "small": "Small MLP + normal training examples",
        "small_knn": "Small MLP + kNN",
        "small_knn_autoencoder": "Small MLP + kNN and autoencoder features",
        "large": "Large MLP",
        "large_knn": "Large MLP + kNN",
        "rbf_svm": "RBF SVM",
        "rbf_svm_knn": "RBF SVM + kNN",
    }
    for key, result in comparison.get("cv_results", {}).items():
        folds = result.get("fold_metrics", [])
        metrics_by_fold = [fold["metrics"] for fold in folds]
        if not metrics_by_fold:
            continue
        metrics: dict[str, object] = {
            "roc_auc": result.get("mean_fold_roc_auc"),
            "partial_roc_auc_fpr_0_1": result.get(
                "mean_fold_partial_roc_auc_fpr_0_1"
            ),
            "f1": result.get("mean_fold_f1"),
            "precision": float(
                np.mean([metric["precision"] for metric in metrics_by_fold])
            ),
            "recall": result.get("mean_fold_recall"),
            "specificity": float(
                np.mean([metric["specificity"] for metric in metrics_by_fold])
            ),
            "false_positives": result.get("false_positives"),
            "false_negatives": sum(
                int(metric["false_negatives"]) for metric in metrics_by_fold
            ),
            "samples": sum(int(metric["samples"]) for metric in metrics_by_fold),
        }
        rows.append(
            _benchmark_row(
                "Supervised Oracle",
                names.get(key, key),
                "5-fold CV mean on historical calibration data",
                metrics,
            )
        )

    historical_files = [
        (
            output_dir / "metrics.json",
            "Selected supervised small_normal_rank",
            "Held-out labeled subset",
            "Supervised Oracle",
        ),
        (
            output_dir / "autoencoder_feature_stack_candidate" / "metrics.json",
            "Supervised MLP + kNN + autoencoder feature stack",
            "Held-out labeled subset",
            "Supervised Oracle",
        ),
        (
            output_dir / "unsupervised" / "metrics.json",
            "Historical normal-only reconstruction autoencoder",
            "Full labeled test set",
            "Strictly Unsupervised",
        ),
    ]
    for path, model_name, basis, paradigm in historical_files:
        if not path.is_file():
            continue
        report = json.loads(path.read_text(encoding="utf-8"))
        evaluation = report.get("evaluation")
        if isinstance(evaluation, dict):
            rows.append(_benchmark_row(paradigm, model_name, basis, evaluation))
    rows.append(
        _benchmark_row(
            "Supervised Oracle",
            "Dual-channel near/far supervised candidate",
            "No real mono-data evaluation; synthetic smoke test only",
            {},
        )
    )
    return rows


def _sort_benchmark_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    paradigm_order = {"Supervised Oracle": 0, "Strictly Unsupervised": 1}
    return sorted(
        rows,
        key=lambda row: (
            paradigm_order.get(str(row["paradigm"]), 2),
            -float(row["dcase_omega"])
            if row["dcase_omega"] is not None
            else float("inf"),
            -float(row["pauc_fpr_0_1"])
            if row["pauc_fpr_0_1"] is not None
            else float("inf"),
        ),
    )


def _write_benchmark_outputs(
    output_dir: Path, rows: list[dict[str, object]]
) -> None:
    columns = [
        "paradigm",
        "model",
        "evaluation_basis",
        "dcase_omega",
        "roc_auc",
        "pauc_fpr_0_1",
        "f1",
        "precision",
        "recall",
        "specificity",
        "false_positives",
        "false_negatives",
        "samples",
    ]
    with (output_dir / "benchmark.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    markdown = [
        "# Comparative benchmark",
        "",
        "Rows are grouped by paradigm and sorted by DCASE Ω, then pAUC, descending.",
        "Historical rows retain their original evaluation basis; do not compare",
        "cross-validation and held-out values as if they were the same split.",
        "",
        "| Paradigm | Model | Evaluation basis | Ω | ROC AUC | pAUC@0.1 | F1 | Precision | Recall | Specificity | FP | FN | N |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        values = [
            row["paradigm"],
            row["model"],
            row["evaluation_basis"],
            row["dcase_omega"],
            row["roc_auc"],
            row["pauc_fpr_0_1"],
            row["f1"],
            row["precision"],
            row["recall"],
            row["specificity"],
            row["false_positives"],
            row["false_negatives"],
            row["samples"],
        ]
        cells = [
            f"{value:.3f}" if isinstance(value, float) else "N/A"
            if value is None
            else str(value)
            for value in values
        ]
        markdown.append("| " + " | ".join(cells) + " |")
    (output_dir / "benchmark_table.md").write_text(
        "\n".join(markdown) + "\n", encoding="utf-8"
    )


def _save_checkpoint(
    path: Path, payload: dict[str, object]
) -> None:
    torch.save(payload, path)


def _tensor(values: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.asarray(values, dtype=np.float32))


def run_benchmark(args: argparse.Namespace) -> dict[str, object]:
    repository = Path(__file__).resolve().parent
    output_dir: Path = args.output_dir
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite existing benchmark files in {output_dir}; choose a new --output-dir."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir()
    existing._set_seed(args.seed)

    data_dir: Path = args.data_dir
    normal_paths = sorted((data_dir / "train").glob("*.wav"))
    test_paths = sorted((data_dir / "test").glob("*.wav"))
    if not normal_paths:
        raise FileNotFoundError(f"No WAV files were found in {data_dir / 'train'}.")
    if not test_paths:
        raise FileNotFoundError(f"No WAV files were found in {data_dir / 'test'}.")
    fit_paths, validation_paths, calibration_paths = _split_normal_paths(
        normal_paths, args.seed
    )
    print(
        f"Normal-only partitions: fit={len(fit_paths)}, "
        f"early-stop={len(validation_paths)}, calibration={len(calibration_paths)}"
    )
    fit_raw = existing.load_features(fit_paths)[:, None, :, :]
    mel_mean = fit_raw.mean(axis=(0, 1, 3))
    mel_std = np.maximum(fit_raw.std(axis=(0, 1, 3)), 1e-4)
    fit_mel_normalized = existing._normalize(fit_raw, mel_mean, mel_std)
    fit_mel = existing._summarize_spectrograms(fit_mel_normalized)
    validation_normalized, validation_mel = _load_normalized_mel(
        validation_paths, mel_mean, mel_std
    )
    calibration_normalized, calibration_mel = _load_normalized_mel(
        calibration_paths, mel_mean, mel_std
    )

    device = existing._get_device(args.device)
    feature_rows: dict[str, dict[str, np.ndarray]] = {}
    calibrators: dict[str, dict[str, object]] = {}
    model_training: dict[str, dict[str, object]] = {}
    model_checkpoints: dict[str, str] = {}

    small_fit = _l2_normalize(fit_mel)
    small_calibration_raw = _cosine_knn_scores(
        small_fit, _l2_normalize(calibration_mel), args.knn_neighbors
    )
    if fit_mel.shape[1] != 640:
        raise ValueError(
            "The pseudo-label MLP expects 640-dim log-mel features, "
            f"got {fit_mel.shape[1]}."
        )
    pseudo_kmeans = KMeans(
        n_clusters=PSEUDO_LABEL_CLUSTER_COUNT,
        random_state=PSEUDO_LABEL_RANDOM_STATE,
        n_init=10,
    )
    pseudo_fit_labels = pseudo_kmeans.fit_predict(small_fit)
    if np.unique(pseudo_fit_labels).size != PSEUDO_LABEL_CLUSTER_COUNT:
        raise RuntimeError(
            "KMeans did not produce all ten normal pseudo-attribute clusters."
        )
    pseudo_validation_features = _l2_normalize(validation_mel)
    pseudo_validation_labels = pseudo_kmeans.predict(pseudo_validation_features)
    pseudo_mlp, pseudo_mlp_history, pseudo_mlp_best_epoch = _fit_pseudolabel_mlp(
        small_fit,
        pseudo_fit_labels,
        pseudo_validation_features,
        pseudo_validation_labels,
        PSEUDO_LABEL_CLUSTER_COUNT,
        device,
        args.epochs,
        args.batch_size,
        args.learning_rate,
        args.early_stopping_patience,
        args.seed,
    )
    pseudo_fit_embeddings = _pseudolabel_embeddings(
        pseudo_mlp, small_fit, device, args.batch_size
    )
    pseudo_validation_embeddings = _pseudolabel_embeddings(
        pseudo_mlp, pseudo_validation_features, device, args.batch_size
    )
    pseudo_calibration_embeddings = _pseudolabel_embeddings(
        pseudo_mlp, _l2_normalize(calibration_mel), device, args.batch_size
    )
    pseudo_calibration_raw = _cosine_knn_scores(
        pseudo_fit_embeddings,
        pseudo_calibration_embeddings,
        args.knn_neighbors,
    )
    freqwise_fit_bands = _frequencywise_bands(fit_mel)
    freqwise_calibration_bands = _frequencywise_bands(calibration_mel)
    freqwise_calibration_raw = _frequencywise_cosine_knn_scores(
        freqwise_fit_bands,
        freqwise_calibration_bands,
        args.knn_neighbors,
    )

    envelope_fit = _envelope_spectrum(fit_paths)
    envelope_calibration = _envelope_spectrum(calibration_paths)
    freqwise_envelope_fit_bands = _frequencywise_bands(envelope_fit)
    freqwise_envelope_calibration_bands = _frequencywise_bands(
        envelope_calibration
    )
    freqwise_envelope_calibration_raw = _frequencywise_cosine_knn_scores(
        freqwise_envelope_fit_bands,
        freqwise_envelope_calibration_bands,
        args.knn_neighbors,
    )
    envelope_test: np.ndarray | None = None
    envelope_fit_features = _l2_normalize(
        np.concatenate([_l2_normalize(fit_mel), _l2_normalize(envelope_fit)], axis=1)
    )
    envelope_calibration_features = _l2_normalize(
        np.concatenate(
            [
                _l2_normalize(calibration_mel),
                _l2_normalize(envelope_calibration),
            ],
            axis=1,
        )
    )
    envelope_neighbor_count = min(args.knn_neighbors, len(envelope_fit_features))
    envelope_neighbors = NearestNeighbors(
        n_neighbors=envelope_neighbor_count, metric="cosine"
    ).fit(envelope_fit_features)
    envelope_calibration_raw = envelope_neighbors.kneighbors(
        envelope_calibration_features, return_distance=True
    )[0].mean(axis=1)

    arc_feature_mean = fit_mel.mean(axis=0)
    arc_feature_std = np.maximum(fit_mel.std(axis=0), 1e-5)
    arc_fit = ((fit_mel - arc_feature_mean) / arc_feature_std).astype(np.float32)
    arc_validation = (
        (validation_mel - arc_feature_mean) / arc_feature_std
    ).astype(np.float32)
    arc_calibration = (
        (calibration_mel - arc_feature_mean) / arc_feature_std
    ).astype(np.float32)
    cluster_names = sorted({_metadata_cluster(path) for path in fit_paths})
    cluster_to_index = {name: index for index, name in enumerate(cluster_names)}
    arc_fit_labels = np.asarray(
        [cluster_to_index[_metadata_cluster(path)] for path in fit_paths],
        dtype=np.int64,
    )
    arc_validation_labels = np.asarray(
        [cluster_to_index.get(_metadata_cluster(path), -1) for path in validation_paths],
        dtype=np.int64,
    )
    arcface, arcface_history, arcface_best_epoch = _fit_arcface(
        arc_fit,
        arc_fit_labels,
        arc_validation,
        arc_validation_labels,
        len(cluster_names),
        device,
        args.epochs,
        args.batch_size,
        args.learning_rate,
        args.early_stopping_patience,
        args.seed,
    )
    arc_fit_embeddings = _arcface_embeddings(
        arcface, arc_fit, device, args.batch_size
    )
    arc_calibration_embeddings = _arcface_embeddings(
        arcface, arc_calibration, device, args.batch_size
    )
    mahalanobis_pooled, mahalanobis_clusters = _fit_mahalanobis(
        arc_fit_embeddings, fit_paths
    )
    arc_calibration_raw = _mahalanobis_scores(
        arc_calibration_embeddings,
        calibration_paths,
        mahalanobis_pooled,
        mahalanobis_clusters,
    )

    ae_mean = fit_mel_normalized.mean(axis=(0, 1, 3))
    ae_std = np.maximum(fit_mel_normalized.std(axis=(0, 1, 3)), 1e-4)
    ae_fit = existing._normalize(fit_mel_normalized, ae_mean, ae_std)[:, 0]
    ae_validation = existing._normalize(
        validation_normalized, ae_mean, ae_std
    )[:, 0]
    ae_calibration = existing._normalize(
        calibration_normalized, ae_mean, ae_std
    )[:, 0]
    dilated_ae, ae_history, ae_best_epoch = _fit_dilated_autoencoder(
        ae_fit,
        ae_validation,
        device,
        args.epochs,
        args.batch_size,
        args.learning_rate,
        args.early_stopping_patience,
        args.seed,
    )
    ae_calibration_raw = _dilated_frame_scores(
        dilated_ae, ae_calibration, device, args.batch_size
    )

    test_normalized, test_mel = _load_normalized_mel(
        test_paths, mel_mean, mel_std
    )
    small_test = _l2_normalize(test_mel)
    small_test_raw = _cosine_knn_scores(small_fit, small_test, args.knn_neighbors)
    pseudo_test_embeddings = _pseudolabel_embeddings(
        pseudo_mlp, small_test, device, args.batch_size
    )
    pseudo_test_raw = _cosine_knn_scores(
        pseudo_fit_embeddings, pseudo_test_embeddings, args.knn_neighbors
    )
    freqwise_test_bands = _frequencywise_bands(test_mel)
    freqwise_test_raw = _frequencywise_cosine_knn_scores(
        freqwise_fit_bands,
        freqwise_test_bands,
        args.knn_neighbors,
    )
    envelope_test = _envelope_spectrum(test_paths)
    freqwise_envelope_test_bands = _frequencywise_bands(envelope_test)
    freqwise_envelope_test_raw = _frequencywise_cosine_knn_scores(
        freqwise_envelope_fit_bands,
        freqwise_envelope_test_bands,
        args.knn_neighbors,
    )
    envelope_test_features = _l2_normalize(
        np.concatenate(
            [_l2_normalize(test_mel), _l2_normalize(envelope_test)], axis=1
        )
    )
    envelope_test_raw = envelope_neighbors.kneighbors(
        envelope_test_features, return_distance=True
    )[0].mean(axis=1)
    arc_test = ((test_mel - arc_feature_mean) / arc_feature_std).astype(np.float32)
    arc_test_embeddings = _arcface_embeddings(
        arcface, arc_test, device, args.batch_size
    )
    arc_test_raw = _mahalanobis_scores(
        arc_test_embeddings, test_paths, mahalanobis_pooled, mahalanobis_clusters
    )
    ae_test = existing._normalize(test_normalized, ae_mean, ae_std)[:, 0]
    ae_test_raw = _dilated_frame_scores(
        dilated_ae, ae_test, device, args.batch_size
    )

    raw_scores = {
        "small_knn_normal_rank": (small_calibration_raw, small_test_raw),
        "logmel_knn_normal_rank": (small_calibration_raw, small_test_raw),
        "kmeans_pseudolabel_mlp_knn_rank": (
            pseudo_calibration_raw,
            pseudo_test_raw,
        ),
        "freqwise_logmel_knn_rank": (
            freqwise_calibration_raw,
            freqwise_test_raw,
        ),
        "freqwise_envelope_knn_rank": (
            freqwise_envelope_calibration_raw,
            freqwise_envelope_test_raw,
        ),
        "bearing_envelope_knn_rank": (
            envelope_calibration_raw,
            envelope_test_raw,
        ),
        "arcface_attr_mahalanobis": (arc_calibration_raw, arc_test_raw),
        "multiscale_dilated_ae_rank": (ae_calibration_raw, ae_test_raw),
    }
    for name, (calibration_raw, test_raw) in raw_scores.items():
        calibration = _rank_scores(
            calibration_paths,
            calibration_raw,
            test_paths,
            test_raw,
            args.maximum_false_positive_rate,
        )
        calibrators[name] = calibration
        feature_rows[name] = {
            "calibration_scores": calibration["calibration_ranks"],
            "test_scores": calibration["query_ranks"],
            "test_thresholds": _threshold_for_paths(
                test_paths,
                float(calibration["pooled_threshold"]),
                calibration["thresholds_by_domain"],
            ),
        }

    ensemble_components = [
        "small_knn_normal_rank",
        "bearing_envelope_knn_rank",
        "arcface_attr_mahalanobis",
    ]
    ensemble_calibration_scores = np.mean(
        [feature_rows[name]["calibration_scores"] for name in ensemble_components],
        axis=0,
    )
    ensemble_test_scores = np.mean(
        [feature_rows[name]["test_scores"] for name in ensemble_components],
        axis=0,
    )
    ensemble_threshold = existing._maximum_fpr_threshold(
        ensemble_calibration_scores, args.maximum_false_positive_rate
    )
    ensemble_thresholds_by_domain: dict[str, float] = {}
    for domain in ("source", "target"):
        mask = np.asarray(
            [existing._domain(path) == domain for path in calibration_paths]
        )
        if int(mask.sum()) >= MIN_DOMAIN_CALIBRATION_CLIPS:
            ensemble_thresholds_by_domain[domain] = (
                existing._maximum_fpr_threshold(
                    ensemble_calibration_scores[mask],
                    args.maximum_false_positive_rate,
                )
            )
    ensemble_calibration_thresholds = _threshold_for_paths(
        calibration_paths, ensemble_threshold, ensemble_thresholds_by_domain
    )
    ensemble_calibration_false_positives = int(
        np.count_nonzero(
            ensemble_calibration_scores >= ensemble_calibration_thresholds
        )
    )
    ensemble_calibration_fpr = (
        ensemble_calibration_false_positives / len(calibration_paths)
    )
    feature_rows["hybrid_rank_fusion_ensemble"] = {
        "calibration_scores": ensemble_calibration_scores,
        "test_scores": ensemble_test_scores,
        "test_thresholds": _threshold_for_paths(
            test_paths, ensemble_threshold, ensemble_thresholds_by_domain
        ),
    }
    calibrators["hybrid_rank_fusion_ensemble"] = {
        "pooled_threshold": ensemble_threshold,
        "thresholds_by_domain": ensemble_thresholds_by_domain,
        "calibration_false_positives": ensemble_calibration_false_positives,
        "calibration_false_positive_rate": ensemble_calibration_fpr,
        "components": ensemble_components,
        "fusion": "equal-weight mean of three normal-rank scores",
    }
    weighted_fusion = _weighted_rank_fusion(
        ENVELOPE_DILATED_FUSION_WEIGHTS,
        feature_rows,
        calibration_paths,
        test_paths,
        args.maximum_false_positive_rate,
    )
    feature_rows["envelope_dilated_fusion_ensemble"] = {
        "calibration_scores": weighted_fusion["calibration_scores"],
        "test_scores": weighted_fusion["test_scores"],
        "test_thresholds": weighted_fusion["test_thresholds"],
    }
    calibrators["envelope_dilated_fusion_ensemble"] = {
        "pooled_threshold": weighted_fusion["pooled_threshold"],
        "thresholds_by_domain": weighted_fusion["thresholds_by_domain"],
        "calibration_false_positives": weighted_fusion[
            "calibration_false_positives"
        ],
        "calibration_false_positive_rate": weighted_fusion[
            "calibration_false_positive_rate"
        ],
        "components": list(ENVELOPE_DILATED_FUSION_WEIGHTS),
        "weights": ENVELOPE_DILATED_FUSION_WEIGHTS,
        "fusion": "weighted mean of envelope, dilated autoencoder, and log-mel normal-rank scores",
    }
    two_model_fusion = _weighted_rank_fusion(
        LOGMEL_ENVELOPE_FUSION_WEIGHTS,
        feature_rows,
        calibration_paths,
        test_paths,
        args.maximum_false_positive_rate,
    )
    feature_rows["logmel_envelope_2model_fusion"] = {
        "calibration_scores": two_model_fusion["calibration_scores"],
        "test_scores": two_model_fusion["test_scores"],
        "test_thresholds": two_model_fusion["test_thresholds"],
    }
    calibrators["logmel_envelope_2model_fusion"] = {
        "pooled_threshold": two_model_fusion["pooled_threshold"],
        "thresholds_by_domain": two_model_fusion["thresholds_by_domain"],
        "calibration_false_positives": two_model_fusion[
            "calibration_false_positives"
        ],
        "calibration_false_positive_rate": two_model_fusion[
            "calibration_false_positive_rate"
        ],
        "components": list(LOGMEL_ENVELOPE_FUSION_WEIGHTS),
        "weights": LOGMEL_ENVELOPE_FUSION_WEIGHTS,
        "fusion": "weighted mean of frequency-wise log-mel k-NN and envelope k-NN normal-rank scores",
    }
    full_envelope_fusion = _weighted_rank_fusion(
        LOGMEL_ENVELOPE_FUSION_WEIGHTS,
        feature_rows,
        calibration_paths,
        test_paths,
        args.maximum_false_positive_rate,
    )
    feature_rows["freqwise_logmel_full_envelope_fusion"] = {
        "calibration_scores": full_envelope_fusion["calibration_scores"],
        "test_scores": full_envelope_fusion["test_scores"],
        "test_thresholds": full_envelope_fusion["test_thresholds"],
    }
    calibrators["freqwise_logmel_full_envelope_fusion"] = {
        "pooled_threshold": full_envelope_fusion["pooled_threshold"],
        "thresholds_by_domain": full_envelope_fusion["thresholds_by_domain"],
        "calibration_false_positives": full_envelope_fusion[
            "calibration_false_positives"
        ],
        "calibration_false_positive_rate": full_envelope_fusion[
            "calibration_false_positive_rate"
        ],
        "components": list(LOGMEL_ENVELOPE_FUSION_WEIGHTS),
        "weights": LOGMEL_ENVELOPE_FUSION_WEIGHTS,
        "fusion": "weighted mean of frequency-wise log-mel k-NN and full envelope k-NN normal-rank scores",
        "equivalent_to": "logmel_envelope_2model_fusion",
    }
    pseudolabel_fusion = _weighted_rank_fusion(
        PSEUDOLABEL_3MODEL_FUSION_WEIGHTS,
        feature_rows,
        calibration_paths,
        test_paths,
        args.maximum_false_positive_rate,
    )
    feature_rows["merl_beater_3model_fusion"] = {
        "calibration_scores": pseudolabel_fusion["calibration_scores"],
        "test_scores": pseudolabel_fusion["test_scores"],
        "test_thresholds": pseudolabel_fusion["test_thresholds"],
    }
    calibrators["merl_beater_3model_fusion"] = {
        "pooled_threshold": pseudolabel_fusion["pooled_threshold"],
        "thresholds_by_domain": pseudolabel_fusion["thresholds_by_domain"],
        "calibration_false_positives": pseudolabel_fusion[
            "calibration_false_positives"
        ],
        "calibration_false_positive_rate": pseudolabel_fusion[
            "calibration_false_positive_rate"
        ],
        "components": list(PSEUDOLABEL_3MODEL_FUSION_WEIGHTS),
        "weights": PSEUDOLABEL_3MODEL_FUSION_WEIGHTS,
        "fusion": "weighted mean of frequency-wise log-mel k-NN, envelope k-NN, and pseudo-label MLP k-NN normal-rank scores",
    }
    freqwise_3way_fusion = _weighted_rank_fusion(
        FREQWISE_3WAY_FUSION_WEIGHTS,
        feature_rows,
        calibration_paths,
        test_paths,
        args.maximum_false_positive_rate,
    )
    feature_rows["freqwise_3way_fusion_ensemble"] = {
        "calibration_scores": freqwise_3way_fusion["calibration_scores"],
        "test_scores": freqwise_3way_fusion["test_scores"],
        "test_thresholds": freqwise_3way_fusion["test_thresholds"],
    }
    calibrators["freqwise_3way_fusion_ensemble"] = {
        "pooled_threshold": freqwise_3way_fusion["pooled_threshold"],
        "thresholds_by_domain": freqwise_3way_fusion["thresholds_by_domain"],
        "calibration_false_positives": freqwise_3way_fusion[
            "calibration_false_positives"
        ],
        "calibration_false_positive_rate": freqwise_3way_fusion[
            "calibration_false_positive_rate"
        ],
        "components": list(FREQWISE_3WAY_FUSION_WEIGHTS),
        "weights": FREQWISE_3WAY_FUSION_WEIGHTS,
        "fusion": "weighted mean of frequency-wise log-mel k-NN, frequency-wise envelope k-NN, and dilated autoencoder normal-rank scores",
    }
    freqwise_2way_fusion = _weighted_rank_fusion(
        FREQWISE_2WAY_FUSION_WEIGHTS,
        feature_rows,
        calibration_paths,
        test_paths,
        args.maximum_false_positive_rate,
    )
    feature_rows["freqwise_2way_fusion_ensemble"] = {
        "calibration_scores": freqwise_2way_fusion["calibration_scores"],
        "test_scores": freqwise_2way_fusion["test_scores"],
        "test_thresholds": freqwise_2way_fusion["test_thresholds"],
    }
    calibrators["freqwise_2way_fusion_ensemble"] = {
        "pooled_threshold": freqwise_2way_fusion["pooled_threshold"],
        "thresholds_by_domain": freqwise_2way_fusion["thresholds_by_domain"],
        "calibration_false_positives": freqwise_2way_fusion[
            "calibration_false_positives"
        ],
        "calibration_false_positive_rate": freqwise_2way_fusion[
            "calibration_false_positive_rate"
        ],
        "components": list(FREQWISE_2WAY_FUSION_WEIGHTS),
        "weights": FREQWISE_2WAY_FUSION_WEIGHTS,
        "fusion": "weighted mean of frequency-wise log-mel k-NN and frequency-wise envelope k-NN normal-rank scores",
    }

    arcface_checkpoint = checkpoint_dir / "arcface_attr_mahalanobis.pt"
    _save_checkpoint(
        arcface_checkpoint,
        {
            "architecture": "arcface_attr_mahalanobis",
            "state_dict": {
                name: tensor.detach().cpu()
                for name, tensor in arcface.state_dict().items()
            },
            "spectrogram_mean": _tensor(mel_mean),
            "spectrogram_std": _tensor(mel_std),
            "input_mean": _tensor(arc_feature_mean),
            "input_std": _tensor(arc_feature_std),
            "metadata_clusters": cluster_names,
            "mahalanobis_pooled_location": _tensor(mahalanobis_pooled.location_),
            "mahalanobis_pooled_precision": _tensor(mahalanobis_pooled.precision_),
            "mahalanobis_cluster_statistics": {
                name: {
                    "location": _tensor(model.location_),
                    "precision": _tensor(model.precision_),
                }
                for name, model in mahalanobis_clusters.items()
            },
            "normal_rank_reference": _tensor(
                calibrators["arcface_attr_mahalanobis"]["overall_reference"]
            ),
            "normal_rank_references_by_domain": {
                name: _tensor(values)
                for name, values in calibrators[
                    "arcface_attr_mahalanobis"
                ]["references_by_domain"].items()
            },
            "threshold": calibrators["arcface_attr_mahalanobis"][
                "pooled_threshold"
            ],
            "thresholds_by_domain": calibrators["arcface_attr_mahalanobis"][
                "thresholds_by_domain"
            ],
        },
    )
    ae_checkpoint = checkpoint_dir / "multiscale_dilated_ae_rank.pt"
    _save_checkpoint(
        ae_checkpoint,
        {
            "architecture": "multiscale_dilated_ae_rank",
            "state_dict": {
                name: tensor.detach().cpu()
                for name, tensor in dilated_ae.state_dict().items()
            },
            "spectrogram_mean": _tensor(mel_mean),
            "spectrogram_std": _tensor(mel_std),
            "mel_mean": _tensor(ae_mean),
            "mel_std": _tensor(ae_std),
            "normal_rank_reference": _tensor(
                calibrators["multiscale_dilated_ae_rank"]["overall_reference"]
            ),
            "normal_rank_references_by_domain": {
                name: _tensor(values)
                for name, values in calibrators[
                    "multiscale_dilated_ae_rank"
                ]["references_by_domain"].items()
            },
            "threshold": calibrators["multiscale_dilated_ae_rank"][
                "pooled_threshold"
            ],
            "thresholds_by_domain": calibrators["multiscale_dilated_ae_rank"][
                "thresholds_by_domain"
            ],
        },
    )
    envelope_checkpoint = checkpoint_dir / "bearing_envelope_knn_rank.pt"
    _save_checkpoint(
        envelope_checkpoint,
        {
            "architecture": "bearing_envelope_knn_rank",
            "normal_reference": _tensor(envelope_fit_features),
            "spectrogram_mean": _tensor(mel_mean),
            "spectrogram_std": _tensor(mel_std),
            "envelope_band_hz": [
                ENVELOPE_LOW_FREQUENCY,
                ENVELOPE_HIGH_FREQUENCY,
            ],
            "modulation_bins": ENVELOPE_BINS,
            "normal_rank_reference": _tensor(
                calibrators["bearing_envelope_knn_rank"]["overall_reference"]
            ),
            "normal_rank_references_by_domain": {
                name: _tensor(values)
                for name, values in calibrators[
                    "bearing_envelope_knn_rank"
                ]["references_by_domain"].items()
            },
            "threshold": calibrators["bearing_envelope_knn_rank"][
                "pooled_threshold"
            ],
            "thresholds_by_domain": calibrators["bearing_envelope_knn_rank"][
                "thresholds_by_domain"
            ],
        },
    )
    ensemble_checkpoint = checkpoint_dir / "hybrid_rank_fusion_ensemble.pt"
    _save_checkpoint(
        ensemble_checkpoint,
        {
            "architecture": "hybrid_rank_fusion_ensemble",
            "fusion": "equal-weight mean of normal-only small-kNN, envelope-kNN, and ArcFace-Mahalanobis rank scores",
            "normal_small_knn_reference": _tensor(small_fit),
            "normal_envelope_reference": _tensor(envelope_fit_features),
            "spectrogram_mean": _tensor(mel_mean),
            "spectrogram_std": _tensor(mel_std),
            "arcface_checkpoint": arcface_checkpoint.name,
            "envelope_checkpoint": envelope_checkpoint.name,
            "small_knn_rank_reference": _tensor(
                calibrators["small_knn_normal_rank"]["overall_reference"]
            ),
            "envelope_rank_reference": _tensor(
                calibrators["bearing_envelope_knn_rank"]["overall_reference"]
            ),
            "arcface_rank_reference": _tensor(
                calibrators["arcface_attr_mahalanobis"]["overall_reference"]
            ),
            "threshold": ensemble_threshold,
            "thresholds_by_domain": ensemble_thresholds_by_domain,
        },
    )
    logmel_checkpoint = checkpoint_dir / "logmel_knn_normal_rank.pt"
    _save_checkpoint(
        logmel_checkpoint,
        {
            "architecture": "logmel_knn_normal_rank",
            "normal_reference": _tensor(small_fit),
            "spectrogram_mean": _tensor(mel_mean),
            "spectrogram_std": _tensor(mel_std),
            "neighbors": args.knn_neighbors,
            "distance": "cosine",
            "normal_rank_reference": _tensor(
                calibrators["logmel_knn_normal_rank"]["overall_reference"]
            ),
            "normal_rank_references_by_domain": {
                name: _tensor(values)
                for name, values in calibrators[
                    "logmel_knn_normal_rank"
                ]["references_by_domain"].items()
            },
            "threshold": calibrators["logmel_knn_normal_rank"][
                "pooled_threshold"
            ],
            "thresholds_by_domain": calibrators["logmel_knn_normal_rank"][
                "thresholds_by_domain"
            ],
        },
    )
    freqwise_checkpoint = checkpoint_dir / "freqwise_logmel_knn_rank.pt"
    _save_checkpoint(
        freqwise_checkpoint,
        {
            "architecture": "freqwise_logmel_knn_rank",
            "normal_reference_bands": _tensor(freqwise_fit_bands),
            "feature_dimension": int(fit_mel.shape[1]),
            "band_count": FREQWISE_BAND_COUNT,
            "band_width": int(freqwise_fit_bands.shape[2]),
            "neighbors": args.knn_neighbors,
            "distance": "cosine",
            "band_aggregation": "temperature-scaled log-mean-exp",
            "aggregation_temperature": FREQWISE_LOGMEANEXP_TEMPERATURE,
            "normal_rank_reference": _tensor(
                calibrators["freqwise_logmel_knn_rank"]["overall_reference"]
            ),
            "normal_rank_references_by_domain": {
                name: _tensor(values)
                for name, values in calibrators[
                    "freqwise_logmel_knn_rank"
                ]["references_by_domain"].items()
            },
            "threshold": calibrators["freqwise_logmel_knn_rank"][
                "pooled_threshold"
            ],
            "thresholds_by_domain": calibrators["freqwise_logmel_knn_rank"][
                "thresholds_by_domain"
            ],
        },
    )
    freqwise_envelope_checkpoint = (
        checkpoint_dir / "freqwise_envelope_knn_rank.pt"
    )
    _save_checkpoint(
        freqwise_envelope_checkpoint,
        {
            "architecture": "freqwise_envelope_knn_rank",
            "normal_reference_bands": _tensor(freqwise_envelope_fit_bands),
            "feature_dimension": ENVELOPE_BINS,
            "band_count": FREQWISE_BAND_COUNT,
            "band_width": int(freqwise_envelope_fit_bands.shape[2]),
            "neighbors": args.knn_neighbors,
            "distance": "cosine",
            "input_features": "Hilbert envelope modulation spectrum",
            "band_aggregation": "temperature-scaled log-mean-exp",
            "aggregation_temperature": FREQWISE_LOGMEANEXP_TEMPERATURE,
            "normal_rank_reference": _tensor(
                calibrators["freqwise_envelope_knn_rank"]["overall_reference"]
            ),
            "normal_rank_references_by_domain": {
                name: _tensor(values)
                for name, values in calibrators[
                    "freqwise_envelope_knn_rank"
                ]["references_by_domain"].items()
            },
            "threshold": calibrators["freqwise_envelope_knn_rank"][
                "pooled_threshold"
            ],
            "thresholds_by_domain": calibrators["freqwise_envelope_knn_rank"][
                "thresholds_by_domain"
            ],
        },
    )
    weighted_fusion_checkpoint = (
        checkpoint_dir / "envelope_dilated_fusion_ensemble.pt"
    )
    _save_checkpoint(
        weighted_fusion_checkpoint,
        {
            "architecture": "envelope_dilated_fusion_ensemble",
            "fusion": calibrators["envelope_dilated_fusion_ensemble"]["fusion"],
            "component_weights": ENVELOPE_DILATED_FUSION_WEIGHTS,
            "component_checkpoints": {
                "bearing_envelope_knn_rank": envelope_checkpoint.name,
                "multiscale_dilated_ae_rank": ae_checkpoint.name,
                "logmel_knn_normal_rank": logmel_checkpoint.name,
            },
            "normal_rank_calibration_scores": _tensor(
                weighted_fusion["calibration_scores"]
            ),
            "threshold": weighted_fusion["pooled_threshold"],
            "thresholds_by_domain": weighted_fusion["thresholds_by_domain"],
            "maximum_false_positive_rate": args.maximum_false_positive_rate,
        },
    )
    two_model_fusion_checkpoint = (
        checkpoint_dir / "logmel_envelope_2model_fusion.pt"
    )
    _save_checkpoint(
        two_model_fusion_checkpoint,
        {
            "architecture": "logmel_envelope_2model_fusion",
            "fusion": calibrators["logmel_envelope_2model_fusion"]["fusion"],
            "component_weights": LOGMEL_ENVELOPE_FUSION_WEIGHTS,
            "component_checkpoints": {
                "freqwise_logmel_knn_rank": freqwise_checkpoint.name,
                "bearing_envelope_knn_rank": envelope_checkpoint.name,
            },
            "normal_rank_calibration_scores": _tensor(
                two_model_fusion["calibration_scores"]
            ),
            "threshold": two_model_fusion["pooled_threshold"],
            "thresholds_by_domain": two_model_fusion["thresholds_by_domain"],
            "maximum_false_positive_rate": args.maximum_false_positive_rate,
        },
    )
    three_way_fusion_checkpoint = (
        checkpoint_dir / "freqwise_3way_fusion_ensemble.pt"
    )
    _save_checkpoint(
        three_way_fusion_checkpoint,
        {
            "architecture": "freqwise_3way_fusion_ensemble",
            "fusion": calibrators["freqwise_3way_fusion_ensemble"]["fusion"],
            "component_weights": FREQWISE_3WAY_FUSION_WEIGHTS,
            "component_checkpoints": {
                "freqwise_logmel_knn_rank": freqwise_checkpoint.name,
                "freqwise_envelope_knn_rank": freqwise_envelope_checkpoint.name,
                "multiscale_dilated_ae_rank": ae_checkpoint.name,
            },
            "normal_rank_calibration_scores": _tensor(
                freqwise_3way_fusion["calibration_scores"]
            ),
            "threshold": freqwise_3way_fusion["pooled_threshold"],
            "thresholds_by_domain": freqwise_3way_fusion["thresholds_by_domain"],
            "maximum_false_positive_rate": args.maximum_false_positive_rate,
        },
    )
    two_way_fusion_checkpoint = (
        checkpoint_dir / "freqwise_2way_fusion_ensemble.pt"
    )
    _save_checkpoint(
        two_way_fusion_checkpoint,
        {
            "architecture": "freqwise_2way_fusion_ensemble",
            "fusion": calibrators["freqwise_2way_fusion_ensemble"]["fusion"],
            "component_weights": FREQWISE_2WAY_FUSION_WEIGHTS,
            "component_checkpoints": {
                "freqwise_logmel_knn_rank": freqwise_checkpoint.name,
                "freqwise_envelope_knn_rank": freqwise_envelope_checkpoint.name,
            },
            "normal_rank_calibration_scores": _tensor(
                freqwise_2way_fusion["calibration_scores"]
            ),
            "threshold": freqwise_2way_fusion["pooled_threshold"],
            "thresholds_by_domain": freqwise_2way_fusion["thresholds_by_domain"],
            "maximum_false_positive_rate": args.maximum_false_positive_rate,
        },
    )
    full_envelope_fusion_checkpoint = (
        checkpoint_dir / "freqwise_logmel_full_envelope_fusion.pt"
    )
    _save_checkpoint(
        full_envelope_fusion_checkpoint,
        {
            "architecture": "freqwise_logmel_full_envelope_fusion",
            "alias_of": "logmel_envelope_2model_fusion",
            "fusion": calibrators[
                "freqwise_logmel_full_envelope_fusion"
            ]["fusion"],
            "component_weights": LOGMEL_ENVELOPE_FUSION_WEIGHTS,
            "component_checkpoints": {
                "freqwise_logmel_knn_rank": freqwise_checkpoint.name,
                "bearing_envelope_knn_rank": envelope_checkpoint.name,
            },
            "normal_rank_calibration_scores": _tensor(
                full_envelope_fusion["calibration_scores"]
            ),
            "threshold": full_envelope_fusion["pooled_threshold"],
            "thresholds_by_domain": full_envelope_fusion["thresholds_by_domain"],
            "maximum_false_positive_rate": args.maximum_false_positive_rate,
        },
    )
    pseudolabel_checkpoint = (
        checkpoint_dir / "kmeans_pseudolabel_mlp_knn_rank.pt"
    )
    _save_checkpoint(
        pseudolabel_checkpoint,
        {
            "architecture": "kmeans_pseudolabel_mlp_knn_rank",
            "state_dict": {
                name: tensor.detach().cpu()
                for name, tensor in pseudo_mlp.state_dict().items()
            },
            "kmeans_cluster_centers": _tensor(pseudo_kmeans.cluster_centers_),
            "kmeans_cluster_count": PSEUDO_LABEL_CLUSTER_COUNT,
            "kmeans_random_state": PSEUDO_LABEL_RANDOM_STATE,
            "input_dimension": int(fit_mel.shape[1]),
            "embedding_dimension": 64,
            "weight_decay": PSEUDO_LABEL_WEIGHT_DECAY,
            "training_feature_noise_std": PSEUDO_LABEL_NOISE_STD,
            "normal_reference_embeddings": _tensor(pseudo_fit_embeddings),
            "normal_rank_reference": _tensor(
                calibrators["kmeans_pseudolabel_mlp_knn_rank"][
                    "overall_reference"
                ]
            ),
            "normal_rank_references_by_domain": {
                name: _tensor(values)
                for name, values in calibrators[
                    "kmeans_pseudolabel_mlp_knn_rank"
                ]["references_by_domain"].items()
            },
            "threshold": calibrators["kmeans_pseudolabel_mlp_knn_rank"][
                "pooled_threshold"
            ],
            "thresholds_by_domain": calibrators[
                "kmeans_pseudolabel_mlp_knn_rank"
            ]["thresholds_by_domain"],
        },
    )
    pseudolabel_fusion_checkpoint = (
        checkpoint_dir / "merl_beater_3model_fusion.pt"
    )
    _save_checkpoint(
        pseudolabel_fusion_checkpoint,
        {
            "architecture": "merl_beater_3model_fusion",
            "fusion": calibrators["merl_beater_3model_fusion"]["fusion"],
            "component_weights": PSEUDOLABEL_3MODEL_FUSION_WEIGHTS,
            "component_checkpoints": {
                "freqwise_logmel_knn_rank": freqwise_checkpoint.name,
                "bearing_envelope_knn_rank": envelope_checkpoint.name,
                "kmeans_pseudolabel_mlp_knn_rank": pseudolabel_checkpoint.name,
            },
            "normal_rank_calibration_scores": _tensor(
                pseudolabel_fusion["calibration_scores"]
            ),
            "threshold": pseudolabel_fusion["pooled_threshold"],
            "thresholds_by_domain": pseudolabel_fusion["thresholds_by_domain"],
            "maximum_false_positive_rate": args.maximum_false_positive_rate,
        },
    )
    model_checkpoints.update(
        {
            "bearing_envelope_knn_rank": str(envelope_checkpoint.relative_to(output_dir)),
            "arcface_attr_mahalanobis": str(arcface_checkpoint.relative_to(output_dir)),
            "multiscale_dilated_ae_rank": str(ae_checkpoint.relative_to(output_dir)),
            "hybrid_rank_fusion_ensemble": str(
                ensemble_checkpoint.relative_to(output_dir)
            ),
            "logmel_knn_normal_rank": str(logmel_checkpoint.relative_to(output_dir)),
            "envelope_dilated_fusion_ensemble": str(
                weighted_fusion_checkpoint.relative_to(output_dir)
            ),
            "freqwise_logmel_knn_rank": str(
                freqwise_checkpoint.relative_to(output_dir)
            ),
            "logmel_envelope_2model_fusion": str(
                two_model_fusion_checkpoint.relative_to(output_dir)
            ),
            "freqwise_envelope_knn_rank": str(
                freqwise_envelope_checkpoint.relative_to(output_dir)
            ),
            "freqwise_3way_fusion_ensemble": str(
                three_way_fusion_checkpoint.relative_to(output_dir)
            ),
            "freqwise_2way_fusion_ensemble": str(
                two_way_fusion_checkpoint.relative_to(output_dir)
            ),
            "freqwise_logmel_full_envelope_fusion": str(
                full_envelope_fusion_checkpoint.relative_to(output_dir)
            ),
            "kmeans_pseudolabel_mlp_knn_rank": str(
                pseudolabel_checkpoint.relative_to(output_dir)
            ),
            "merl_beater_3model_fusion": str(
                pseudolabel_fusion_checkpoint.relative_to(output_dir)
            ),
        }
    )
    model_training.update(
        {
            "bearing_envelope_knn_rank": {
                "bandpass_hz": [
                    ENVELOPE_LOW_FREQUENCY,
                    ENVELOPE_HIGH_FREQUENCY,
                ],
                "modulation_spectrum_bins": ENVELOPE_BINS,
                "neighbors": envelope_neighbor_count,
                "distance": "cosine",
            },
            "arcface_attr_mahalanobis": {
                "epochs_trained": len(arcface_history),
                "best_epoch": arcface_best_epoch,
                "architecture": "640 -> 256 -> 64",
                "angular_margin": 0.3,
                "logit_scale": 30.0,
                "normal_metadata_clusters": dict(
                    Counter(_metadata_cluster(path) for path in fit_paths)
                ),
            },
            "multiscale_dilated_ae_rank": {
                "epochs_trained": len(ae_history),
                "best_epoch": ae_best_epoch,
                "loss": "L1 + spectral convergence",
                "dilations": [1, 2, 4],
                "score": "mean of the top 10% frame reconstruction errors",
            },
            "logmel_knn_normal_rank": {
                "feature_dimension": int(fit_mel.shape[1]),
                "neighbors": args.knn_neighbors,
                "distance": "cosine",
                "reference_clips": len(small_fit),
            },
            "envelope_dilated_fusion_ensemble": {
                "components": list(ENVELOPE_DILATED_FUSION_WEIGHTS),
                "weights": ENVELOPE_DILATED_FUSION_WEIGHTS,
                "threshold_calibration": "normal-only calibration ranks",
            },
            "freqwise_logmel_knn_rank": {
                "feature_dimension": int(fit_mel.shape[1]),
                "band_count": FREQWISE_BAND_COUNT,
                "band_width": int(freqwise_fit_bands.shape[2]),
                "neighbors": args.knn_neighbors,
                "distance": "cosine",
                "band_aggregation": "temperature-scaled log-mean-exp",
                "aggregation_temperature": FREQWISE_LOGMEANEXP_TEMPERATURE,
            },
            "logmel_envelope_2model_fusion": {
                "components": list(LOGMEL_ENVELOPE_FUSION_WEIGHTS),
                "weights": LOGMEL_ENVELOPE_FUSION_WEIGHTS,
                "threshold_calibration": "normal-only calibration ranks",
            },
            "freqwise_envelope_knn_rank": {
                "feature_dimension": ENVELOPE_BINS,
                "band_count": FREQWISE_BAND_COUNT,
                "band_width": int(freqwise_envelope_fit_bands.shape[2]),
                "neighbors": args.knn_neighbors,
                "distance": "cosine",
                "input_features": "Hilbert envelope modulation spectrum",
                "band_aggregation": "temperature-scaled log-mean-exp",
                "aggregation_temperature": FREQWISE_LOGMEANEXP_TEMPERATURE,
            },
            "freqwise_3way_fusion_ensemble": {
                "components": list(FREQWISE_3WAY_FUSION_WEIGHTS),
                "weights": FREQWISE_3WAY_FUSION_WEIGHTS,
                "threshold_calibration": "normal-only calibration ranks",
            },
            "freqwise_2way_fusion_ensemble": {
                "components": list(FREQWISE_2WAY_FUSION_WEIGHTS),
                "weights": FREQWISE_2WAY_FUSION_WEIGHTS,
                "threshold_calibration": "normal-only calibration ranks",
            },
            "freqwise_logmel_full_envelope_fusion": {
                "components": list(LOGMEL_ENVELOPE_FUSION_WEIGHTS),
                "weights": LOGMEL_ENVELOPE_FUSION_WEIGHTS,
                "equivalent_to": "logmel_envelope_2model_fusion",
                "threshold_calibration": "normal-only calibration ranks",
            },
            "kmeans_pseudolabel_mlp_knn_rank": {
                "architecture": "640 -> 256 -> 64 -> 10",
                "pseudo_label_clusters": PSEUDO_LABEL_CLUSTER_COUNT,
                "kmeans_random_state": PSEUDO_LABEL_RANDOM_STATE,
                "kmeans_training_clips": len(fit_paths),
                "cluster_counts": {
                    str(cluster): int(count)
                    for cluster, count in enumerate(
                        np.bincount(
                            pseudo_fit_labels,
                            minlength=PSEUDO_LABEL_CLUSTER_COUNT,
                        )
                    )
                },
                "epochs_trained": len(pseudo_mlp_history),
                "best_epoch": pseudo_mlp_best_epoch,
                "loss": "cross-entropy on normal-only KMeans pseudo-labels",
                "optimizer": "AdamW",
                "weight_decay": PSEUDO_LABEL_WEIGHT_DECAY,
                "training_feature_noise_std": PSEUDO_LABEL_NOISE_STD,
                "embedding_dimension": 64,
                "normal_fit_embeddings": len(pseudo_fit_embeddings),
                "normal_validation_embeddings": len(
                    pseudo_validation_embeddings
                ),
                "neighbors": args.knn_neighbors,
                "distance": "cosine",
            },
            "merl_beater_3model_fusion": {
                "components": list(PSEUDOLABEL_3MODEL_FUSION_WEIGHTS),
                "weights": PSEUDOLABEL_3MODEL_FUSION_WEIGHTS,
                "threshold_calibration": "normal-only calibration ranks",
            },
        }
    )

    # Test labels are first read after all unsupervised fitting and calibration.
    test_labels = existing.labels_from_paths(test_paths)
    new_model_reports: dict[str, dict[str, object]] = {}
    new_rows: list[dict[str, object]] = []
    per_file_scores: dict[str, np.ndarray] = {}
    for name in NEW_MODEL_NAMES:
        values = feature_rows[name]
        test_scores = values["test_scores"]
        thresholds = values["test_thresholds"]
        evaluation = _evaluate_rank_scores(test_labels, test_scores, thresholds)
        calibration = calibrators[name]
        report = {
            "model": name,
            "paradigm": "Strictly Unsupervised",
            "training_clips": len(fit_paths),
            "early_stopping_normal_clips": (
                0
                if name
                in (
                    "logmel_knn_normal_rank",
                    "envelope_dilated_fusion_ensemble",
                    "freqwise_logmel_knn_rank",
                    "logmel_envelope_2model_fusion",
                    "freqwise_envelope_knn_rank",
                    "freqwise_3way_fusion_ensemble",
                    "freqwise_2way_fusion_ensemble",
                    "freqwise_logmel_full_envelope_fusion",
                    "merl_beater_3model_fusion",
                )
                else len(validation_paths)
            ),
            "threshold_calibration_normal_clips": len(calibration_paths),
            "threshold_calibration_false_positives": calibration[
                "calibration_false_positives"
            ],
            "threshold_calibration_false_positive_rate": calibration[
                "calibration_false_positive_rate"
            ],
            "maximum_false_positive_rate": args.maximum_false_positive_rate,
            "threshold": calibration["pooled_threshold"],
            "thresholds_by_domain": calibration["thresholds_by_domain"],
            "normal_rank_calibration": "fit/calibration use normal-only train/ recordings",
            "evaluation_label_usage": "test labels read only after all model fitting and calibration",
            "evaluation": evaluation,
            "checkpoint": model_checkpoints.get(name),
        }
        if name == "arcface_attr_mahalanobis":
            report["training"] = model_training[name]
        if name == "multiscale_dilated_ae_rank":
            report["training"] = model_training[name]
        if name == "logmel_knn_normal_rank":
            report["training"] = model_training[name]
        if name == "freqwise_logmel_knn_rank":
            report["training"] = model_training[name]
        if name == "freqwise_envelope_knn_rank":
            report["training"] = model_training[name]
        if name == "kmeans_pseudolabel_mlp_knn_rank":
            report["training"] = model_training[name]
        if name == "hybrid_rank_fusion_ensemble":
            report["components"] = ensemble_components
            report["fusion"] = calibration["fusion"]
        if name == "envelope_dilated_fusion_ensemble":
            report["components"] = calibration["components"]
            report["component_weights"] = calibration["weights"]
            report["fusion"] = calibration["fusion"]
        if name == "logmel_envelope_2model_fusion":
            report["components"] = calibration["components"]
            report["component_weights"] = calibration["weights"]
            report["fusion"] = calibration["fusion"]
        if name in (
            "freqwise_3way_fusion_ensemble",
            "freqwise_2way_fusion_ensemble",
            "freqwise_logmel_full_envelope_fusion",
            "merl_beater_3model_fusion",
        ):
            report["components"] = calibration["components"]
            report["component_weights"] = calibration["weights"]
            report["fusion"] = calibration["fusion"]
            if name == "freqwise_logmel_full_envelope_fusion":
                report["equivalent_to"] = calibration["equivalent_to"]
        new_model_reports[name] = report
        new_rows.append(
            _benchmark_row(
                "Strictly Unsupervised",
                name,
                "Held-out labeled test set (normal-only train/calibration)",
                evaluation,
            )
        )
        per_file_scores[name] = test_scores

    historical_rows = _historical_benchmark_rows(repository)
    benchmark_rows = _sort_benchmark_rows(historical_rows + new_rows)
    benchmark = {
        "dcase_omega_definition": "harmonic mean of ROC AUC and standardized pAUC at FPR <= 0.1",
        "dcase_omega_formula": "2 * ROC_AUC * pAUC / (ROC_AUC + pAUC)",
        "maximum_false_positive_rate": args.maximum_false_positive_rate,
        "strict_unsupervised_training_data": "train/ normal-only recordings; no test labels used until final evaluation",
        "normal_partitions": {
            "fit": len(fit_paths),
            "early_stopping": len(validation_paths),
            "threshold_calibration": len(calibration_paths),
        },
        "seed": args.seed,
        "device": str(device),
        "models": new_model_reports,
        "benchmark_rows_sorted_by_paradigm_omega_pauc": benchmark_rows,
        "historical_sources_read_only": [
            "outputs/model_comparison.json",
            "outputs/metrics.json",
            "outputs/autoencoder_feature_stack_candidate/metrics.json",
            "outputs/unsupervised/metrics.json",
        ],
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(benchmark, indent=2), encoding="utf-8"
    )
    _write_benchmark_outputs(output_dir, benchmark_rows)
    with (output_dir / "per_file_scores.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "paradigm",
                "model",
                "file",
                "label",
                "normal_rank_score",
                "threshold",
                "prediction",
            ]
        )
        for name, scores in per_file_scores.items():
            thresholds = feature_rows[name]["test_thresholds"]
            for path, label, score, threshold in zip(
                test_paths, test_labels, scores, thresholds
            ):
                writer.writerow(
                    [
                        "Strictly Unsupervised",
                        name,
                        path.name,
                        "anomaly" if label else "normal",
                        f"{score:.8f}",
                        f"{threshold:.8f}",
                        int(score >= threshold),
                    ]
                )
    print(f"Saved separate comparative study: {output_dir}")
    print(f"Saved sorted model table: {output_dir / 'benchmark.csv'}")
    print(f"Saved DCASE Omega results: {output_dir / 'metrics.json'}")
    for name, report in new_model_reports.items():
        evaluation = report["evaluation"]
        print(
            f"{name}: Omega={evaluation['dcase_harmonic_mean_omega']:.4f}, "
            f"pAUC={evaluation['partial_roc_auc_fpr_0_1']:.4f}"
        )
    return benchmark


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a non-destructive comparative benchmark for bearing anomalies."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "bearing",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent
        / "outputs"
        / "comparative_study",
        help="must be a new or empty directory; existing results are never overwritten",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--early-stopping-patience", type=int, default=7)
    parser.add_argument("--knn-neighbors", type=int, default=10)
    parser.add_argument(
        "--maximum-false-positive-rate", type=float, default=0.1
    )
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    parser.set_defaults(handler=run_benchmark)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1.")
    if args.batch_size < 1 or args.knn_neighbors < 1:
        raise ValueError("--batch-size and --knn-neighbors must be at least 1.")
    if args.learning_rate <= 0:
        raise ValueError("--learning-rate must be positive.")
    if args.early_stopping_patience < 1:
        raise ValueError("--early-stopping-patience must be at least 1.")
    if not 0 < args.maximum_false_positive_rate < 1:
        raise ValueError("--maximum-false-positive-rate must be between 0 and 1.")
    args.handler(args)


if __name__ == "__main__":
    main()
