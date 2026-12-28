"""Statistical metrics used by the CLEAR-Mammo article experiments.

The functions in this module operate only on NumPy arrays.  Keeping them
independent from the model code makes the hallucination, calibration, and
paired-comparison analyses reproducible from saved prediction CSV files.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


EPS = 1e-12


def _as_arrays(y_true, y_prob):
    labels = np.asarray(y_true, dtype=np.int64)
    probabilities = np.asarray(y_prob, dtype=np.float64)
    if labels.ndim != 1 or probabilities.ndim != 1:
        raise ValueError("y_true and y_prob must be one-dimensional")
    if len(labels) != len(probabilities):
        raise ValueError("y_true and y_prob must have the same length")
    if len(labels) == 0:
        raise ValueError("metrics require at least one sample")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("binary metrics require labels in {0, 1}")
    if not np.isfinite(probabilities).all():
        raise ValueError("probabilities must be finite")
    return labels, np.clip(probabilities, 0.0, 1.0)


def expected_calibration_error(y_true, y_prob, n_bins: int = 15) -> float:
    """Equal-width expected calibration error for binary probabilities."""
    labels, probabilities = _as_arrays(y_true, y_prob)
    if n_bins < 1:
        raise ValueError("n_bins must be positive")
    confidences = np.maximum(probabilities, 1.0 - probabilities)
    predictions = (probabilities >= 0.5).astype(np.int64)
    correctness = (predictions == labels).astype(np.float64)
    # ``right=True`` keeps p=1.0 inside the final bin.
    bin_ids = np.digitize(confidences, np.linspace(0.0, 1.0, n_bins + 1)[1:], right=True)
    ece = 0.0
    for bin_id in range(n_bins):
        in_bin = bin_ids == bin_id
        if not np.any(in_bin):
            continue
        weight = float(np.mean(in_bin))
        ece += weight * abs(float(np.mean(correctness[in_bin])) - float(np.mean(confidences[in_bin])))
    return float(ece)


def probability_calibration_error(y_true, y_prob, n_bins: int = 10) -> float:
    """ECE for the predicted probability of the positive class.

    Unlike confidence ECE, this definition directly compares the observed
    malignant fraction with the mean predicted malignant probability in each
    equal-width bin.  It is therefore the appropriate form for a clinical
    probability-calibration analysis.
    """
    labels, probabilities = _as_arrays(y_true, y_prob)
    if n_bins < 1:
        raise ValueError("n_bins must be positive")
    bin_ids = np.digitize(
        probabilities, np.linspace(0.0, 1.0, n_bins + 1)[1:], right=True
    )
    ece = 0.0
    for bin_id in range(n_bins):
        in_bin = bin_ids == bin_id
        if not np.any(in_bin):
            continue
        ece += float(np.mean(in_bin)) * abs(
            float(np.mean(labels[in_bin])) - float(np.mean(probabilities[in_bin]))
        )
    return float(ece)


def calibration_bins(y_true, y_prob, n_bins: int = 10) -> list[dict]:
    """Return equal-width reliability-diagram bin statistics."""
    labels, probabilities = _as_arrays(y_true, y_prob)
    if n_bins < 1:
        raise ValueError("n_bins must be positive")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(probabilities, edges[1:], right=True)
    rows = []
    for bin_id in range(n_bins):
        in_bin = bin_ids == bin_id
        count = int(np.sum(in_bin))
        rows.append({
            "bin": bin_id,
            "lower": float(edges[bin_id]),
            "upper": float(edges[bin_id + 1]),
            "count": count,
            "mean_probability": (
                float(np.mean(probabilities[in_bin])) if count else float("nan")
            ),
            "event_rate": float(np.mean(labels[in_bin])) if count else float("nan"),
        })
    return rows


def brier_score(y_true, y_prob) -> float:
    labels, probabilities = _as_arrays(y_true, y_prob)
    return float(np.mean((probabilities - labels) ** 2))


def negative_log_likelihood(y_true, y_prob) -> float:
    labels, probabilities = _as_arrays(y_true, y_prob)
    probabilities = np.clip(probabilities, EPS, 1.0 - EPS)
    return float(-np.mean(labels * np.log(probabilities) + (1 - labels) * np.log(1 - probabilities)))


def apply_temperature(y_prob, temperature: float):
    """Apply scalar temperature scaling to binary probabilities."""
    _, probabilities = _as_arrays(np.zeros(len(y_prob), dtype=np.int64), y_prob)
    if not np.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("temperature must be finite and positive")
    clipped = np.clip(probabilities, EPS, 1.0 - EPS)
    logits = np.log(clipped) - np.log1p(-clipped)
    scaled_logits = np.clip(logits / float(temperature), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-scaled_logits))


def fit_temperature(y_true, y_prob, lower: float = 0.01, upper: float = 100.0) -> float:
    """Fit one positive scalar temperature by validation-set NLL.

    Optimization is performed in log-temperature space with a deterministic
    golden-section search, avoiding a SciPy dependency in evaluation jobs.
    """
    labels, probabilities = _as_arrays(y_true, y_prob)
    if lower <= 0.0 or upper <= lower:
        raise ValueError("temperature bounds must satisfy 0 < lower < upper")

    def objective(log_temperature):
        scaled = apply_temperature(probabilities, math.exp(log_temperature))
        return negative_log_likelihood(labels, scaled)

    left, right = math.log(lower), math.log(upper)
    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    x1 = right - ratio * (right - left)
    x2 = left + ratio * (right - left)
    f1, f2 = objective(x1), objective(x2)
    for _ in range(96):
        if f1 <= f2:
            right, x2, f2 = x2, x1, f1
            x1 = right - ratio * (right - left)
            f1 = objective(x1)
        else:
            left, x1, f1 = x1, x2, f2
            x2 = left + ratio * (right - left)
            f2 = objective(x2)
    candidates = [lower, math.exp((left + right) / 2.0), 1.0, upper]
    return float(min(candidates, key=lambda value: objective(math.log(value))))


def normalized_predictive_entropy(y_prob):
    """Binary predictive entropy normalized to the interval [0, 1]."""
    _, probabilities = _as_arrays(np.zeros(len(y_prob), dtype=np.int64), y_prob)
    clipped = np.clip(probabilities, EPS, 1.0 - EPS)
    entropy = -(
        clipped * np.log(clipped) + (1.0 - clipped) * np.log(1.0 - clipped)
    )
    return entropy / math.log(2.0)


def error_detection_auroc(y_true, y_prob, uncertainty=None) -> float:
    """AUROC for using uncertainty to detect an incorrect prediction.

    Evidential models should pass their explicit uncertainty.  For softmax
    models the fallback score is ``1 - max_class_probability``.
    """
    labels, probabilities = _as_arrays(y_true, y_prob)
    predictions = (probabilities >= 0.5).astype(np.int64)
    errors = (predictions != labels).astype(np.int64)
    if len(np.unique(errors)) < 2:
        return float("nan")
    if uncertainty is None:
        scores = 1.0 - np.maximum(probabilities, 1.0 - probabilities)
    else:
        scores = np.asarray(uncertainty, dtype=np.float64)
        if scores.shape != probabilities.shape or not np.isfinite(scores).all():
            raise ValueError("uncertainty must be finite and match y_prob")
    return float(roc_auc_score(errors, scores))


def error_detection_auprc(y_true, y_prob, uncertainty=None) -> float:
    """AUPRC for detecting incorrect predictions from uncertainty."""
    labels, probabilities = _as_arrays(y_true, y_prob)
    predictions = (probabilities >= 0.5).astype(np.int64)
    errors = (predictions != labels).astype(np.int64)
    if len(np.unique(errors)) < 2:
        return float("nan")
    if uncertainty is None:
        scores = normalized_predictive_entropy(probabilities)
    else:
        scores = np.asarray(uncertainty, dtype=np.float64)
        if scores.shape != probabilities.shape or not np.isfinite(scores).all():
            raise ValueError("uncertainty must be finite and match y_prob")
    return float(average_precision_score(errors, scores))


def selective_risk_curve(y_true, y_prob, uncertainty=None):
    """Return coverage and error risk after retaining least-uncertain cases."""
    labels, probabilities = _as_arrays(y_true, y_prob)
    predictions = (probabilities >= 0.5).astype(np.int64)
    errors = (predictions != labels).astype(np.float64)
    if uncertainty is None:
        scores = 1.0 - np.maximum(probabilities, 1.0 - probabilities)
    else:
        scores = np.asarray(uncertainty, dtype=np.float64)
        if scores.shape != probabilities.shape or not np.isfinite(scores).all():
            raise ValueError("uncertainty must be finite and match y_prob")
    order = np.argsort(scores, kind="stable")
    cumulative_errors = np.cumsum(errors[order])
    retained = np.arange(1, len(labels) + 1)
    coverage = retained / len(labels)
    risk = cumulative_errors / retained
    return coverage.astype(np.float64), risk.astype(np.float64)


def area_under_risk_coverage(y_true, y_prob, uncertainty=None) -> float:
    """Empirical area under the risk-coverage curve (lower is better)."""
    _, risk = selective_risk_curve(y_true, y_prob, uncertainty)
    return float(np.mean(risk))


def risk_at_coverage(y_true, y_prob, coverage: float, uncertainty=None) -> float:
    """Error risk after retaining the least-uncertain requested fraction."""
    labels, probabilities = _as_arrays(y_true, y_prob)
    if not 0.0 < coverage <= 1.0:
        raise ValueError("coverage must be within (0, 1]")
    predictions = (probabilities >= 0.5).astype(np.int64)
    errors = (predictions != labels).astype(np.float64)
    if uncertainty is None:
        scores = normalized_predictive_entropy(probabilities)
    else:
        scores = np.asarray(uncertainty, dtype=np.float64)
        if scores.shape != probabilities.shape or not np.isfinite(scores).all():
            raise ValueError("uncertainty must be finite and match y_prob")
    retained = max(1, int(math.ceil(coverage * len(labels))))
    order = np.argsort(scores, kind="stable")
    return float(np.mean(errors[order[:retained]]))


def binary_classification_metrics(y_true, y_prob, uncertainty=None, n_bins: int = 15) -> dict:
    labels, probabilities = _as_arrays(y_true, y_prob)
    predictions = (probabilities >= 0.5).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    auc = float(roc_auc_score(labels, probabilities)) if len(np.unique(labels)) == 2 else float("nan")
    explicit_uncertainty = None if uncertainty is None else np.asarray(uncertainty, dtype=np.float64)
    if explicit_uncertainty is not None:
        if explicit_uncertainty.shape != probabilities.shape or not np.isfinite(explicit_uncertainty).all():
            raise ValueError("uncertainty must be finite and match y_prob")
        median_uncertainty = float(np.median(explicit_uncertainty))
        overconfident = (predictions != labels) & (explicit_uncertainty < median_uncertainty)
        overconfident_error_rate = float(np.mean(overconfident))
    else:
        overconfident_error_rate = float("nan")
    coverage, risk = selective_risk_curve(labels, probabilities, explicit_uncertainty)
    aurc = (
        float(np.sum((risk[1:] + risk[:-1]) * np.diff(coverage) * 0.5))
        if len(coverage) > 1 else float(risk[0])
    )
    return {
        "AUC": auc,
        "Acc": float(accuracy_score(labels, predictions)),
        "Sen": float(tp / (tp + fn)) if (tp + fn) else float("nan"),
        "Spec": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "F1": float(f1_score(labels, predictions, zero_division=0)),
        "BalAcc": float(balanced_accuracy_score(labels, predictions)),
        "ECE": expected_calibration_error(labels, probabilities, n_bins=n_bins),
        "Brier": brier_score(labels, probabilities),
        "NLL": negative_log_likelihood(labels, probabilities),
        "error_detection_AUROC": error_detection_auroc(
            labels, probabilities, explicit_uncertainty
        ),
        "AURC": aurc,
        "overconfident_error_rate": overconfident_error_rate,
    }


def stratified_bootstrap_ci(
    y_true,
    values,
    metric: Callable[[np.ndarray, np.ndarray], float],
    n_bootstrap: int = 2000,
    confidence: float = 0.95,
    seed: int = 2026,
):
    """Percentile CI with class-stratified resampling."""
    labels = np.asarray(y_true, dtype=np.int64)
    values = np.asarray(values)
    if len(labels) != len(values):
        raise ValueError("y_true and values must have the same length")
    if n_bootstrap < 1:
        return float("nan"), float("nan")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between zero and one")
    class_indices = [np.flatnonzero(labels == label) for label in (0, 1)]
    if any(len(indices) == 0 for indices in class_indices):
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(n_bootstrap):
        sampled = np.concatenate([
            rng.choice(indices, size=len(indices), replace=True)
            for indices in class_indices
        ])
        try:
            estimate = float(metric(labels[sampled], values[sampled]))
        except (ValueError, ZeroDivisionError):
            continue
        if np.isfinite(estimate):
            estimates.append(estimate)
    if not estimates:
        return float("nan"), float("nan")
    alpha = (1.0 - confidence) / 2.0
    return tuple(float(value) for value in np.quantile(estimates, [alpha, 1.0 - alpha]))


def paired_delong_test(y_true, probabilities_a, probabilities_b) -> dict:
    """Two-sided paired DeLong test for two ROC AUCs on the same cases."""
    labels, scores_a = _as_arrays(y_true, probabilities_a)
    labels_b, scores_b = _as_arrays(y_true, probabilities_b)
    if not np.array_equal(labels, labels_b):
        raise ValueError("paired predictions must use identical labels")
    positive = labels == 1
    negative = labels == 0
    m = int(np.sum(positive))
    n = int(np.sum(negative))
    if m < 2 or n < 2:
        return {
            "auc_a": float("nan"), "auc_b": float("nan"),
            "auc_difference": float("nan"), "z": float("nan"), "p_value": float("nan"),
        }

    score_matrix = np.vstack([scores_a, scores_b])
    pos_scores = score_matrix[:, positive]
    neg_scores = score_matrix[:, negative]
    # Comparison kernel: 1 for positive > negative, 0.5 for a tie.
    comparisons = (
        (pos_scores[:, :, None] > neg_scores[:, None, :]).astype(np.float64)
        + 0.5 * (pos_scores[:, :, None] == neg_scores[:, None, :])
    )
    v10 = np.mean(comparisons, axis=2)
    v01 = np.mean(comparisons, axis=1)
    aucs = np.mean(v10, axis=1)
    covariance = np.atleast_2d(np.cov(v10, bias=False)) / m + np.atleast_2d(np.cov(v01, bias=False)) / n
    contrast = np.array([1.0, -1.0])
    variance = float(contrast @ covariance @ contrast.T)
    difference = float(aucs[0] - aucs[1])
    if variance <= 0.0 or not np.isfinite(variance):
        z_value = float("nan")
        p_value = 1.0 if abs(difference) <= EPS else float("nan")
    else:
        z_value = difference / math.sqrt(variance)
        p_value = math.erfc(abs(z_value) / math.sqrt(2.0))
    return {
        "auc_a": float(aucs[0]),
        "auc_b": float(aucs[1]),
        "auc_difference": difference,
        "z": float(z_value),
        "p_value": float(p_value),
    }
