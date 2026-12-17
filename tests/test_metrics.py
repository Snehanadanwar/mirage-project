"""Unit tests for the shared decision layer: metrics, temperature scaling and conformal prediction."""
import numpy as np
import pytest
from scipy.special import expit

from mirage.common import (compute_metrics, conformal_verdict, equal_error_rate, expected_calibration_error,
                           fit_conformal, fit_temperature)


def simulate(n, rng, shift=0.0):
    y = rng.integers(0, 2, n)
    z = (2 * y - 1) * 1.5 + rng.normal(0, 1.5, n) - shift * 2 * (y == 1)
    return y, z


def test_eer_perfect_and_random():
    y = np.array([0] * 50 + [1] * 50)
    assert equal_error_rate(y, np.r_[np.zeros(50), np.ones(50)]) == pytest.approx(0.0)
    rng = np.random.default_rng(0)
    assert equal_error_rate(rng.integers(0, 2, 20000), rng.random(20000)) == pytest.approx(0.5, abs=0.03)


def test_ece_is_small_for_calibrated_probabilities():
    rng = np.random.default_rng(1)
    p = rng.random(50000)
    y = (rng.random(50000) < p).astype(int)
    assert expected_calibration_error(y, p) < 0.02
    assert expected_calibration_error(y, np.where(p > 0.5, 0.999, 0.001)) > 0.1  # over-confident


def test_temperature_recovers_overconfidence():
    rng = np.random.default_rng(2)
    z_true = rng.normal(0, 2, 40000)
    y = (rng.random(40000) < expit(z_true)).astype(int)
    assert fit_temperature(y, 3.0 * z_true) == pytest.approx(3.0, rel=0.1)


def test_temperature_does_not_change_auc():
    rng = np.random.default_rng(3)
    y, z = simulate(5000, rng)
    assert compute_metrics(y, z, 1.0)["auc"] == pytest.approx(compute_metrics(y, z, 4.0)["auc"])


def test_conformal_guarantee_holds_in_distribution():
    rng = np.random.default_rng(4)
    yv, zv = simulate(4000, rng)
    t = fit_temperature(yv, zv)
    conf = fit_conformal(yv, expit(zv / t), alpha=0.05)
    yt, zt = simulate(40000, rng)
    m = compute_metrics(yt, zt, t, conf)
    assert m["cp_coverage_authentic"] >= 0.94 and m["cp_coverage_synthetic"] >= 0.94
    assert m["cp_false_accusation"] <= 0.06


def test_conformal_guarantee_breaks_under_shift():
    rng = np.random.default_rng(5)
    yv, zv = simulate(4000, rng)
    t = fit_temperature(yv, zv)
    conf = fit_conformal(yv, expit(zv / t))
    ys, zs = simulate(40000, rng, shift=1.0)  # synthetic items now look more authentic
    assert compute_metrics(ys, zs, t, conf)["cp_coverage_synthetic"] < 0.9


def test_conformal_verdicts():
    conf = {"alpha": 0.05, "q_authentic": 0.6, "q_synthetic": 0.6}
    assert conformal_verdict(0.95, conf) == "likely synthetic"
    assert conformal_verdict(0.05, conf) == "likely authentic"
    assert conformal_verdict(0.5, conf) == "uncertain"


def test_compute_metrics_keys():
    rng = np.random.default_rng(6)
    y, z = simulate(500, rng)
    m = compute_metrics(y, z, 1.0, fit_conformal(y, expit(z)))
    for k in ("acc", "f1", "auc", "eer", "ece", "cp_coverage", "cp_false_accusation", "cp_singleton_rate"):
        assert k in m and 0.0 <= m[k] <= 1.0
