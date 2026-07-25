from __future__ import annotations

import numpy as np
import pytest

from robustask.eval.bootstrap import paired_bootstrap_interval
from robustask.metrics import (
    expected_calibration_error,
    multiclass_brier,
    negative_log_likelihood,
)


def test_metrics_match_hand_computed_values() -> None:
    posterior = {"a": 0.75, "b": 0.25}
    assert multiclass_brier(posterior, "a") == pytest.approx(0.125)
    assert negative_log_likelihood(posterior, "a") == pytest.approx(
        -np.log(0.75)
    )
    assert expected_calibration_error(
        np.array([0.8, 0.8]),
        np.array([1.0, 0.0]),
        bins=5,
    ) == pytest.approx(0.3)


def test_paired_bootstrap_reports_exact_constant_difference() -> None:
    first = np.array([1.0, 1.0, 1.0])
    second = np.array([0.25, 0.25, 0.25])
    mean, lower, upper = paired_bootstrap_interval(
        first,
        second,
        samples=50,
        seed=13,
    )
    assert mean == pytest.approx(0.75)
    assert lower == pytest.approx(0.75)
    assert upper == pytest.approx(0.75)
