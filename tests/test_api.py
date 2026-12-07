"""Tests de l'API FastAPI (prédiction + explications + monitoring)."""

import json
import os
from pathlib import Path

from credit_xai import config


def test_health(api_client):
    body = api_client.get("/health").json()
    assert body["status"] == "ok"


def test_model_info(api_client):
    body = api_client.get("/model/info?top=5").json()
    assert len(body["global_importance"]) == 5
    assert 0 < body["decision_threshold"] < 1
    assert body["metrics"]["test_roc_auc"] > 0.7


def test_predict_returns_prediction_and_top3_shap(api_client, application, explainable):
    resp = api_client.post("/predict", json=application)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert 0.0 <= body["probability_default"] <= 1.0
    assert body["prediction"] == int(body["probability_default"] >= body["threshold"])
    assert body["decision"] == ("high_risk" if body["prediction"] else "low_risk")
    assert len(body["top_factors"]) == 3
    assert {f["feature"] for f in body["top_factors"]} <= set(config.MODEL_FEATURES)
    assert "Principaux facteurs" in body["explanation"]
    # Cohérence avec l'explainer : mêmes facteurs que l'explication directe.
    model, _ = explainable
    import pandas as pd

    direct = model.explain(pd.DataFrame([application]))[0]
    assert [f["feature"] for f in direct["top_factors"]] == [f["feature"] for f in body["top_factors"]]


def test_predict_rejects_unknown_category(api_client, application):
    application["checking_status"] = "unknown"
    assert api_client.post("/predict", json=application).status_code == 422


def test_predict_rejects_missing_field(api_client, application):
    application.pop("age")
    assert api_client.post("/predict", json=application).status_code == 422


def test_predict_rejects_out_of_range(api_client, application):
    application["duration"] = 0
    assert api_client.post("/predict", json=application).status_code == 422


def test_batch(api_client, application):
    resp = api_client.post("/predict/batch", json={"applications": [application, application]})
    assert resp.status_code == 200
    preds = resp.json()["predictions"]
    assert len(preds) == 2 and preds[0] == preds[1]


def test_narrative_falls_back_to_template_without_llm(api_client, application):
    body = api_client.post("/explain/narrative", json=application).json()
    assert body["narrative_source"] == "template"
    assert body["narrative"]


def test_predictions_are_logged_with_shap(api_client, application):
    api_client.post("/predict", json=application)
    lines = Path(os.environ["PREDICTION_LOG_PATH"]).read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[-1])
    assert set(record["shap_values"]) == set(config.MODEL_FEATURES)
    assert record["features"]["age"] == application["age"]


def test_drift_endpoint(api_client, application):
    assert api_client.get("/monitoring/drift").status_code == 409  # pas assez de données
    api_client.post("/predict/batch", json={"applications": [application] * 40})
    body = api_client.get("/monitoring/drift").json()
    assert body["n_current"] == 40
    # 40 fois le même client : distribution dégénérée => dérive des explications détectée.
    assert body["overall_status"] == "alert"
