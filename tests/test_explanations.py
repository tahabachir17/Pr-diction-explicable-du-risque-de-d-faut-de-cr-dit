"""Validation de la cohérence des explications SHAP."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from credit_xai import config


def test_model_performance_floor(trained):
    assert trained["metrics"]["roc_auc"] > 0.70


def test_sensitive_features_are_excluded():
    for f in config.SENSITIVE_FEATURES:
        assert f not in config.FEATURES


def test_shap_additivity(model, trained):
    """Efficience : base_value + Σ SHAP = logit(probabilité prédite)."""
    X = trained["X_test"]
    shap_df = model.shap_values(X)
    p = np.clip(model.predict_proba(X), 1e-9, 1 - 1e-9)
    recon = model.expected_value + shap_df.sum(axis=1).values
    np.testing.assert_allclose(recon, np.log(p / (1 - p)), atol=1e-3)


def test_one_shap_value_per_original_feature(model, trained):
    shap_df = model.shap_values(trained["X_test"].iloc[:5])
    assert list(shap_df.columns) == config.FEATURES
    assert not shap_df.isna().any().any()


def test_top3_factors_are_the_largest_contributions(model, trained):
    X = trained["X_test"].iloc[:50]
    for res in model.explain(X):
        factors = res["top_factors"]
        assert len(factors) == 3
        mags = [abs(f["shap_value"]) for f in factors]
        assert mags == sorted(mags, reverse=True)
        all_abs = sorted((abs(v) for v in res["shap_values"].values()), reverse=True)
        assert np.isclose(mags[0], all_abs[0])
        for f in factors:
            expected = "augmente le risque" if f["shap_value"] > 0 else "diminue le risque"
            assert f["impact"] == expected


def test_explanations_are_deterministic(model, trained):
    X = trained["X_test"].iloc[:20]
    a = model.shap_values(X)
    b = model.shap_values(X)
    pd.testing.assert_frame_equal(a, b)


def test_prediction_consistent_with_threshold(model, trained):
    for res in model.explain(trained["X_test"].iloc[:30]):
        assert 0.0 <= res["default_probability"] <= 1.0
        assert res["prediction"] == int(res["default_probability"] >= res["threshold"])


def test_global_importance_is_plausible(trained):
    """Le solde du compte courant est le prédicteur le plus connu du German Credit."""
    top5 = list(trained["importance"].index[:5])
    assert "checking_status" in top5
    assert {"duration", "credit_amount"} & set(top5)


def test_domain_coherence_checking_status(model, trained):
    """Un compte à découvert (<0) doit, en moyenne, augmenter le risque davantage
    que l'absence de compte courant (« no checking »)."""
    X = trained["X_test"]
    shap_cs = model.shap_values(X)["checking_status"]
    neg = shap_cs[X["checking_status"] == "<0"].mean()
    none = shap_cs[X["checking_status"] == "no checking"].mean()
    assert neg > 0 > none


def test_domain_coherence_duration(model, trained):
    """Plus le crédit est long, plus la contribution SHAP de la durée est élevée."""
    X = trained["X_test"]
    rho = spearmanr(X["duration"], model.shap_values(X)["duration"]).statistic
    assert rho > 0.5


def test_local_perturbation_moves_shap_in_expected_direction(model, trained):
    x = trained["X_test"].iloc[[0]].copy()
    x_good = x.assign(checking_status="no checking")
    x_bad = x.assign(checking_status="<0")
    assert model.predict_proba(x_bad)[0] > model.predict_proba(x_good)[0]
    assert (model.shap_values(x_bad)["checking_status"].iloc[0]
            > model.shap_values(x_good)["checking_status"].iloc[0])
