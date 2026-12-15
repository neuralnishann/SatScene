import numpy as np
import torch

from satscene.metrics import (
    fit_temperature,
    mcnemar_exact,
    risk_coverage_curve,
    stratified_bootstrap_intervals,
)


def test_temperature_scaling_reduces_overconfidence_without_changing_predictions():
    logits = torch.tensor([[8.0, 0.0], [0.0, 8.0], [5.0, 0.0], [0.0, 5.0]])
    targets = np.asarray([0, 0, 1, 1])
    temperature = fit_temperature(logits, targets)

    before = torch.softmax(logits, dim=1)
    after = torch.softmax(logits / temperature, dim=1)

    assert temperature > 1
    assert torch.equal(before.argmax(dim=1), after.argmax(dim=1))
    assert after.max(dim=1).values.mean() < before.max(dim=1).values.mean()


def test_risk_coverage_keeps_high_confidence_examples_first():
    probabilities = np.asarray([[0.9, 0.1], [0.6, 0.4], [0.2, 0.8]])
    targets = np.asarray([0, 1, 0])

    curve = risk_coverage_curve(probabilities, targets)

    assert curve["coverage"] == [1 / 3, 2 / 3, 1.0]
    np.testing.assert_allclose(curve["risk"], [0.0, 0.5, 2 / 3])
    assert curve["confidence_threshold"] == [0.9, 0.8, 0.6]


def test_stratified_bootstrap_and_exact_mcnemar_are_deterministic():
    targets = np.asarray([0, 0, 1, 1])
    predictions_a = np.asarray([0, 0, 1, 0])
    predictions_b = np.asarray([0, 1, 1, 1])

    intervals = stratified_bootstrap_intervals(
        targets, predictions_a, num_classes=2, samples=100, seed=3,
    )
    test = mcnemar_exact(targets, predictions_a, predictions_b)

    assert set(intervals) == {"accuracy", "macro_f1", "balanced_accuracy"}
    assert all(0 <= lo <= hi <= 1 for lo, hi in intervals.values())
    assert test == {
        "a_only_correct": 1,
        "b_only_correct": 1,
        "discordant": 2,
        "p_value": 1.0,
    }
