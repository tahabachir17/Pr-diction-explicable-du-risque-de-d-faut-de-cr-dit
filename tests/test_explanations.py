"""Validation de la cohérence des explications SHAP (locales, globales, MLflow, Registry)."""

import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient
from scipy.stats import spearmanr

from credit_xai import config
from credit_xai.explain import additivity_error, global_importance, top_factors
from credit_xai.model import SHAP_PREFIX


# ---------------------------------------------------------------- propriétés SHAP
def test_local_accuracy_additivity(explainable, dataset):
    """Efficience : base_value + Σ SHAP = logit(P(défaut)) pour chaque client."""
    model, _ = explainable
    assert additivity_error(model, dataset["X_test"]) < 1e-4


def test_shap_shape_and_feature_names(explainable, dataset):
    model, _ = explainable
    values = model.shap_values(dataset["X_test"])
    assert values.shape == (len(dataset["X_test"]), len(config.MODEL_FEATURES))
    assert model.feature_names == config.MODEL_FEATURES
    assert np.isfinite(values).all()


def test_explanations_are_deterministic(explainable, dataset):
    model, _ = explainable
    X = dataset["X_test"].head(20)
    np.testing.assert_array_equal(model.shap_values(X), model.shap_values(X))


def test_row_explanation_independent_of_batch(explainable, dataset):
    """L'explication d'un client ne dépend pas des autres lignes du lot."""
    model, _ = explainable
    X = dataset["X_test"].head(10)
    batch = model.shap_values(X)
    single = model.shap_values(X.iloc[[3]])
    np.testing.assert_allclose(batch[3], single[0], atol=1e-6)


def test_top_factors_are_sorted_and_signed(explainable, dataset):
    model, _ = explainable
    for res in model.explain(dataset["X_test"].head(25), top_k=3):
        factors = res["top_factors"]
        assert [f["rank"] for f in factors] == [1, 2, 3]
        magnitudes = [abs(f["shap_value"]) for f in factors]
        assert magnitudes == sorted(magnitudes, reverse=True)
        max_abs = max(abs(v) for v in res["shap_values"].values())
        assert magnitudes[0] == pytest.approx(max_abs, abs=1e-6)
        for f in factors:
            assert f["direction"] == ("increases_risk" if f["shap_value"] > 0 else "decreases_risk")
            assert f["label"] == config.FEATURE_LABELS[f["feature"]]


def test_top_factors_report_raw_values(explainable, dataset):
    model, _ = explainable
    row = dataset["X_test"].iloc[[0]]
    res = model.explain(row)[0]
    for f in res["top_factors"]:
        raw = row.iloc[0][f["feature"]]
        assert f["value"] == (int(raw) if isinstance(raw, float) and raw.is_integer() else raw)


def test_top_factors_helper():
    factors = top_factors({"a": 0.1, "b": -0.5, "c": 0.3, "d": 0.0}, {"a": 1, "b": "x", "c": 2.0, "d": 0}, 2)
    assert [f["feature"] for f in factors] == ["b", "c"]
    assert factors[0]["direction"] == "decreases_risk" and factors[1]["value"] == 2


# --------------------------------------------------------------- cohérence métier
def test_global_importance_is_sorted_and_plausible(explainable, dataset):
    model, _ = explainable
    imp = global_importance(model.shap_values(dataset["X_test"]), model.feature_names)
    assert imp["mean_abs_shap"].is_monotonic_decreasing
    # Le solde du compte courant est le facteur dominant connu du German Credit.
    assert "checking_status" in imp["feature"].head(3).tolist()


def test_checking_status_effect_has_expected_sign(explainable, dataset):
    """Compte débiteur (<0) => augmente le risque ; pas de compte courant => le réduit."""
    model, _ = explainable
    X = dataset["X_test"]
    contrib = pd.Series(model.shap_frame(X)["checking_status"].values, index=X["checking_status"].values)
    assert contrib.loc["<0"].mean() > 0
    assert contrib.loc["no checking"].mean() < 0


def test_tree_and_kernel_explainers_agree(trained, explainable, dataset):
    """Les importances TreeExplainer et KernelExplainer (mlflow.shap) ont le même classement."""
    model, _ = explainable
    mlflow.set_tracking_uri(trained["tracking_uri"])
    path = mlflow.artifacts.download_artifacts(run_id=trained["run_id"], artifact_path="model_explanations_shap")
    kernel = np.abs(np.load(f"{path}/shap_values.npy")).mean(axis=0)
    tree = np.abs(model.shap_values(dataset["X_test"].iloc[:25])).mean(axis=0)
    assert spearmanr(kernel, tree).statistic > 0.7


# --------------------------------------------------------- intégration MLflow
def test_pyfunc_output_matches_explainer(trained, explainable, dataset):
    model, _ = explainable
    X = dataset["X_test"].head(15)
    out = mlflow.pyfunc.load_model(trained["local_model_path"]).predict(X)
    np.testing.assert_allclose(out["probability_default"], model.predict_proba(X), atol=1e-6)
    shap_cols = [c for c in out.columns if c.startswith(SHAP_PREFIX)]
    assert len(shap_cols) == len(config.MODEL_FEATURES)
    np.testing.assert_allclose(out[shap_cols].values, model.shap_values(X), atol=1e-6)


def test_mlflow_run_contains_shap_artifacts(trained):
    client = MlflowClient(trained["tracking_uri"])
    shap_files = {a.path for a in client.list_artifacts(trained["run_id"], "shap")}
    for name in (
        "global_importance.csv",
        "shap_summary_beeswarm.png",
        "shap_importance_bar.png",
        "shap_waterfall_risky.png",
        "reference_shap_values.parquet",
        "local_explanations_examples.json",
    ):
        assert f"shap/{name}" in shap_files
    run = client.get_run(trained["run_id"])
    assert "shap_mean_abs.checking_status" in run.data.metrics
    assert run.data.metrics["shap_additivity_max_error"] < 1e-4
    assert run.data.tags["explainer"] == "shap.TreeExplainer"


def test_registry_version_has_shap_tags_and_champion_alias(trained):
    client = MlflowClient(trained["tracking_uri"])
    version = client.get_model_version(config.REGISTERED_MODEL_NAME, trained["registered_version"])
    assert version.tags["validation_status"] == "passed"
    assert version.tags["shap.top_features"].split(",")[:1] == [version.tags["shap.top1"]]
    assert "mean abs SHAP" in version.description
    champion = client.get_model_version_by_alias(config.REGISTERED_MODEL_NAME, config.CHAMPION_ALIAS)
    assert champion.version == version.version


def test_registry_model_carries_its_explainer(trained, dataset):
    """Le modèle servi depuis le Registry (@champion) embarque son explainer."""
    from credit_xai.model import load_explainable_model

    mlflow.set_tracking_uri(trained["tracking_uri"])
    model, metadata = load_explainable_model(f"models:/{config.REGISTERED_MODEL_NAME}@{config.CHAMPION_ALIAS}")
    assert metadata["threshold"] == pytest.approx(trained["threshold"])
    assert additivity_error(model, dataset["X_test"].head(30)) < 1e-4
