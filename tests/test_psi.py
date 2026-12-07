import numpy as np
import pandas as pd
import pytest

from monitoring.psi import explanation_drift_report, noise_threshold, psi, psi_categorical, status


def test_psi_identical_distributions_is_zero():
    x = np.random.default_rng(0).normal(size=5000)
    assert psi(x, x) == pytest.approx(0.0, abs=1e-12)


def test_psi_detects_mean_shift():
    rng = np.random.default_rng(0)
    ref, cur = rng.normal(size=5000), rng.normal(loc=1.0, size=5000)
    assert psi(ref, cur) > 0.25


def test_psi_same_population_is_small():
    rng = np.random.default_rng(1)
    assert psi(rng.normal(size=5000), rng.normal(size=5000)) < 0.02


def test_psi_is_non_negative_and_increasing_with_shift():
    rng = np.random.default_rng(2)
    ref = rng.normal(size=3000)
    values = [psi(ref, rng.normal(loc=s, size=3000)) for s in (0.0, 0.3, 0.6, 1.0)]
    assert all(v >= 0 for v in values)
    assert values == sorted(values)


def test_psi_constant_reference():
    assert psi(np.zeros(100), np.zeros(50)) == 0.0


def test_psi_categorical():
    ref = pd.Series(["a"] * 50 + ["b"] * 50)
    assert psi_categorical(ref, ref) == pytest.approx(0.0)
    assert psi_categorical(ref, pd.Series(["a"] * 90 + ["b"] * 10)) > 0.25


def test_noise_threshold_shrinks_with_sample_size():
    assert noise_threshold(200, 400, 10) > noise_threshold(2000, 4000, 10) > 0
    assert noise_threshold(200, 400, 1) == 0.0


def test_status_levels():
    assert status(0.05) == "stable"
    assert status(0.15) == "warning"
    assert status(0.40) == "alert"
    assert status(0.15, noise=0.2) == "stable"  # écart compatible avec le bruit


def test_explanation_drift_report_stable_vs_alert():
    rng = np.random.default_rng(3)
    cols = ["f1", "f2", "f3", "f4", "f5"]
    scale = np.array([1.0, 0.8, 0.6, 0.4, 0.2])
    ref = pd.DataFrame(rng.normal(size=(2000, 5)) * scale, columns=cols)
    same = pd.DataFrame(rng.normal(size=(2000, 5)) * scale, columns=cols)
    drift = same.copy()
    drift["f1"] = drift["f1"] + 1.5
    assert explanation_drift_report(ref, same)["overall_status"] == "stable"
    report = explanation_drift_report(ref, drift)
    assert report["overall_status"] == "alert"
    assert report["shap_psi"][0]["feature"] == "f1"
