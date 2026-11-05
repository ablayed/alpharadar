from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.research.evaluation.p5a_train import (
    _coverage_thresholds_or_abstain,
    _logistic_complete_case_scores,
)


def test_t121_logistic_scores_complete_cases_and_all_missing_is_abstention() -> None:
    x_train = np.arange(90, dtype=np.float64).reshape(30, 3)
    y = np.tile(np.array([0, 1, 2]), 10)
    scaler = StandardScaler().fit(x_train)
    model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=5000).fit(
        scaler.transform(x_train), y)
    class_to_col = {int(c): i for i, c in enumerate(model.classes_)}
    x = np.arange(300, dtype=np.float64).reshape(100, 3)
    complete = np.zeros(100, dtype=bool)
    complete[:70] = True

    indices, probabilities = _logistic_complete_case_scores(
        model, scaler, x, complete, class_to_col)
    assert len(indices) == 70
    assert probabilities.shape == (70, 3)
    assert np.isfinite(probabilities).all()

    indices, probabilities = _logistic_complete_case_scores(
        model, scaler, x, np.zeros(100, dtype=bool), class_to_col)
    assert indices.size == 0
    assert probabilities.shape == (0, 3)


def test_c1_empty_calibration_means_no_natural_calls() -> None:
    thresholds, status = _coverage_thresholds_or_abstain(np.empty(0, dtype=np.float64))
    assert status == "NO_COMPLETE_CASE_CALIBRATION_ROWS"
    assert set(thresholds) == {"0.05", "0.1", "0.2"}
    assert all(value is None for value in thresholds.values())
