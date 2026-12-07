import numpy as np
import pandas as pd

from monitoring.psi import drift_summary, importance_rank_shift, psi, psi_status


def test_psi_identical_distribution_is_near_zero():
    rng = np.random.default_rng(0)
    a = rng.normal(size=5000)
    b = rng.normal(size=5000)
    assert psi(a, b) < 0.02


def test_psi_detects_shift():
    rng = np.random.default_rng(1)
    a = rng.normal(size=5000)
    b = rng.normal(loc=1.0, size=5000)
    assert psi(a, b) > 0.25


def test_psi_is_non_negative_and_handles_constant_reference():
    assert psi(np.zeros(100), np.zeros(100)) >= 0
    assert psi(np.zeros(100), np.ones(100)) > 0.25


def test_psi_ignores_nan_and_empty():
    assert np.isnan(psi([], [1, 2, 3]))
    assert psi([1, 2, np.nan, 3] * 50, [1, 2, 3] * 50) < 0.05


def test_psi_status_thresholds():
    assert psi_status(0.05) == "stable"
    assert psi_status(0.15) == "warning"
    assert psi_status(0.30) == "drift"


def test_importance_rank_shift_identical():
    rng = np.random.default_rng(2)
    df = pd.DataFrame(rng.normal(size=(200, 6)) * np.arange(1, 7), columns=list("abcdef"))
    out = importance_rank_shift(df, df)
    assert out["spearman_rank_correlation"] > 0.99
    assert out["top_k_overlap"] == 1.0


def test_drift_summary_status():
    rng = np.random.default_rng(3)
    ref = pd.DataFrame({"x": rng.normal(size=1000), "y": rng.normal(size=1000)})
    same = pd.DataFrame({"x": rng.normal(size=1000), "y": rng.normal(size=1000)})
    shifted = same.assign(x=same["x"] + 2)
    assert drift_summary(ref, same)["overall_status"] == "stable"
    s = drift_summary(ref, shifted)
    assert s["overall_status"] == "drift"
    assert s["shap_psi"][0]["feature"] == "x"
