"""Small, dependency-free statistics helpers."""
from __future__ import annotations

import math
from typing import Tuple


def wilson_interval(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Wilson score interval for a binomial proportion (default 95 %).

    With observed accuracy ``p_hat = k / n``, this inverts the score test. Let
    ``d = 1 + z²/n``. The centre is
    ``(p_hat + z²/(2n)) / d`` and the half-width is
    ``z * sqrt(p_hat*(1-p_hat)/n + z²/(4n²)) / d``.
    Thus the interval is centre ± half-width. ``z=1.96`` gives the usual
    approximate 95% interval. It quantifies binomial sampling uncertainty,
    not variation from retraining; see docs/MATHEMATICAL_METHODS.md.
    """
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (centre - half, centre + half)


def calibration_summary(probabilities, targets, bins: int = 10) -> dict:
    """Return top-label expected calibration error and reliability-bin values.

    ``probabilities`` must have shape (samples, classes); bins use equal-width
    confidence intervals. Empty bins are omitted from the returned curve.

    For each example i, ``c_i = max_j p_ij`` and
    ``a_i = 1[argmax_j p_ij = y_i]``. For equal-width confidence bins B_m,
    ECE = sum_m (|B_m| / N) * |mean(a_i in B_m) - mean(c_i in B_m)|.
    ECE depends on the binning convention and is a descriptive statistic, not
    a proper scoring rule. This implementation uses ten equal-width bins by
    default, with the upper endpoint included in the final bin.
    """
    import numpy as np

    probs = np.asarray(probabilities, dtype=float)
    targets = np.asarray(targets, dtype=int)
    if probs.ndim != 2 or len(probs) != len(targets):
        raise ValueError("probabilities must be (n_samples, n_classes) and match targets")
    if len(targets) == 0:
        return {"ece": 0.0, "bins": []}
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == targets
    edges = np.linspace(0.0, 1.0, bins + 1)
    curve, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (confidence >= lo) & ((confidence <= hi) if hi == 1 else (confidence < hi))
        if in_bin.any():
            mean_confidence = float(confidence[in_bin].mean())
            accuracy = float(correct[in_bin].mean())
            count = int(in_bin.sum())
            ece += count / len(targets) * abs(accuracy - mean_confidence)
            curve.append({"confidence": mean_confidence, "accuracy": accuracy, "count": count})
    return {"ece": float(ece), "bins": curve}


def multiclass_brier_score(probabilities, targets, num_classes: int) -> float:
    """Mean multiclass Brier score (lower is better).

    Let ``Y_ic = 1[y_i = c]`` be the one-hot target. This function returns
    ``(1/N) * sum_i sum_c (p_ic - Y_ic)^2``. It is a strictly proper
    probability score for the multiclass outcome; the unnormalized sum over
    classes has range [0, 2]. See docs/MATHEMATICAL_METHODS.md.
    """
    import numpy as np

    probs = np.asarray(probabilities, dtype=float)
    targets = np.asarray(targets, dtype=int)
    if len(targets) == 0:
        return 0.0
    one_hot = np.eye(num_classes, dtype=float)[targets]
    return float(np.square(probs - one_hot).sum(axis=1).mean())


def fit_temperature(logits, targets, max_iter: int = 50) -> float:
    """Fit a single validation-only temperature by minimizing cross-entropy."""
    import torch
    import torch.nn.functional as functional

    logits_tensor = torch.as_tensor(logits, dtype=torch.float64, device="cpu")
    targets_tensor = torch.as_tensor(targets, dtype=torch.long, device="cpu")
    if logits_tensor.ndim != 2 or len(logits_tensor) != len(targets_tensor):
        raise ValueError("logits must be (n_samples, n_classes) and match targets")
    if not len(targets_tensor):
        raise ValueError("cannot calibrate on an empty validation set")
    if max_iter < 1:
        raise ValueError("max_iter must be positive")

    log_temperature = torch.zeros((), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [log_temperature], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe"
    )

    def closure():
        optimizer.zero_grad()
        loss = functional.cross_entropy(
            logits_tensor / log_temperature.exp(), targets_tensor
        )
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_temperature.detach().exp().clamp(min=1e-3, max=1e3))


def risk_coverage_curve(probabilities, targets) -> dict:
    """Return top-label error risk as low-confidence examples are rejected."""
    import numpy as np

    probs = np.asarray(probabilities, dtype=float)
    truth = np.asarray(targets, dtype=int)
    if probs.ndim != 2 or len(probs) != len(truth):
        raise ValueError("probabilities must be (n_samples, n_classes) and match targets")
    if not len(truth):
        raise ValueError("cannot compute risk-coverage for an empty dataset")
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == truth
    order = np.argsort(-confidence, kind="stable")
    retained_correct = np.cumsum(correct[order])
    count = np.arange(1, len(truth) + 1)
    return {
        "coverage": (count / len(truth)).tolist(),
        "risk": (1.0 - retained_correct / count).tolist(),
        "confidence_threshold": confidence[order].tolist(),
    }


def stratified_bootstrap_intervals(
    targets,
    predictions,
    num_classes: int,
    samples: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict:
    """Stratified percentile intervals for accuracy, macro-F1 and balanced accuracy."""
    import numpy as np
    from sklearn.metrics import balanced_accuracy_score, f1_score

    truth = np.asarray(targets, dtype=int)
    predicted = np.asarray(predictions, dtype=int)
    if truth.ndim != 1 or predicted.shape != truth.shape:
        raise ValueError("targets and predictions must be matching 1D arrays")
    if not len(truth):
        raise ValueError("cannot bootstrap an empty dataset")
    if samples < 1 or not 0 < alpha < 1:
        raise ValueError("samples must be positive and alpha must be between 0 and 1")
    strata = [np.flatnonzero(truth == class_id) for class_id in range(num_classes)]
    strata = [indices for indices in strata if len(indices)]
    rng = np.random.default_rng(seed)
    values = np.empty((samples, 3), dtype=float)
    for sample_index in range(samples):
        indices = np.concatenate([
            rng.choice(class_indices, size=len(class_indices), replace=True)
            for class_indices in strata
        ])
        sample_truth = truth[indices]
        sample_predictions = predicted[indices]
        values[sample_index] = (
            np.mean(sample_truth == sample_predictions),
            f1_score(
                sample_truth, sample_predictions, labels=list(range(num_classes)),
                average="macro", zero_division=0,
            ),
            balanced_accuracy_score(sample_truth, sample_predictions),
        )
    names = ("accuracy", "macro_f1", "balanced_accuracy")
    lower, upper = np.quantile(values, [alpha / 2, 1 - alpha / 2], axis=0)
    return {
        name: [float(lo), float(hi)]
        for name, lo, hi in zip(names, lower, upper)
    }


def mcnemar_exact(targets, predictions_a, predictions_b) -> dict:
    """Exact paired McNemar/binomial test using discordant correct predictions."""
    import numpy as np
    from scipy.stats import binomtest

    truth = np.asarray(targets, dtype=int)
    pred_a = np.asarray(predictions_a, dtype=int)
    pred_b = np.asarray(predictions_b, dtype=int)
    if truth.ndim != 1 or pred_a.shape != truth.shape or pred_b.shape != truth.shape:
        raise ValueError("targets and both prediction arrays must be matching 1D arrays")
    a_only = int(np.sum((pred_a == truth) & (pred_b != truth)))
    b_only = int(np.sum((pred_a != truth) & (pred_b == truth)))
    discordant = a_only + b_only
    p_value = (
        float(binomtest(a_only, discordant, p=0.5, alternative="two-sided").pvalue)
        if discordant
        else 1.0
    )
    return {
        "a_only_correct": a_only,
        "b_only_correct": b_only,
        "discordant": discordant,
        "p_value": p_value,
    }
