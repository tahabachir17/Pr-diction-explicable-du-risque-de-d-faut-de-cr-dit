"""API FastAPI : prédiction du risque de défaut + explication SHAP locale.

Endpoints
---------
GET  /health              état du service et version du modèle chargé
GET  /model/info          métriques, seuil métier, explication globale (top features SHAP)
POST /predict             prédiction + top-3 facteurs SHAP (+ explication textuelle)
POST /predict/batch       idem pour une liste de demandes
POST /explain/narrative   explication en langage naturel (GenAI, repli sur template)
GET  /monitoring/drift    PSI des valeurs SHAP des prédictions servies vs référence

Chargement du modèle : variable MODEL_URI (ex. `models:/credit-risk-xai@champion` avec
MLFLOW_TRACKING_URI), sinon export local `artifacts/model` produit par train.py.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import pandas as pd  # noqa: E402
from fastapi import FastAPI, HTTPException, Query  # noqa: E402
from pydantic import BaseModel, ConfigDict, Field  # noqa: E402

from credit_xai import config  # noqa: E402
from credit_xai.explain import template_narrative  # noqa: E402
from credit_xai.genai import generate_narrative  # noqa: E402
from credit_xai.model import load_explainable_model  # noqa: E402

logger = logging.getLogger("credit-xai-api")

DEFAULT_MODEL_URI = str(config.ARTIFACTS_DIR / "model")


# ----------------------------------------------------------------- schémas
class CreditApplication(BaseModel):
    """Une demande de crédit (variables du German Credit Dataset)."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "checking_status": "<0",
                "duration": 48,
                "credit_history": "existing paid",
                "purpose": "radio/tv",
                "credit_amount": 5951,
                "savings_status": "<100",
                "employment": "1<=X<4",
                "installment_commitment": 2,
                "personal_status": "female div/dep/mar",
                "other_parties": "none",
                "residence_since": 2,
                "property_magnitude": "real estate",
                "age": 22,
                "other_payment_plans": "none",
                "housing": "own",
                "existing_credits": 1,
                "job": "skilled",
                "num_dependents": 1,
                "own_telephone": "none",
                "foreign_worker": "yes",
            }
        }
    )

    checking_status: Literal["<0", "0<=X<200", ">=200", "no checking"]
    duration: int = Field(..., ge=1, le=120, description="Durée du crédit en mois")
    credit_history: Literal[
        "no credits/all paid", "all paid", "existing paid", "delayed previously", "critical/other existing credit"
    ]
    purpose: Literal[
        "new car",
        "used car",
        "furniture/equipment",
        "radio/tv",
        "domestic appliance",
        "repairs",
        "education",
        "retraining",
        "business",
        "other",
    ]
    credit_amount: float = Field(..., gt=0, le=100_000, description="Montant (DM)")
    savings_status: Literal["<100", "100<=X<500", "500<=X<1000", ">=1000", "no known savings"]
    employment: Literal["unemployed", "<1", "1<=X<4", "4<=X<7", ">=7"]
    installment_commitment: int = Field(..., ge=1, le=4, description="Mensualité en % du revenu (1 à 4)")
    personal_status: Literal["male div/sep", "female div/dep/mar", "male single", "male mar/wid"]
    other_parties: Literal["none", "co applicant", "guarantor"]
    residence_since: int = Field(..., ge=1, le=4)
    property_magnitude: Literal["real estate", "life insurance", "car", "no known property"]
    age: int = Field(..., ge=18, le=100)
    other_payment_plans: Literal["bank", "stores", "none"]
    housing: Literal["rent", "own", "for free"]
    existing_credits: int = Field(..., ge=1, le=10)
    job: Literal["unemp/unskilled non res", "unskilled resident", "skilled", "high qualif/self emp/mgmt"]
    num_dependents: int = Field(..., ge=0, le=10)
    own_telephone: Literal["none", "yes"]
    foreign_worker: Literal["yes", "no"]


class Factor(BaseModel):
    rank: int
    feature: str
    label: str
    value: Any
    shap_value: float = Field(..., description="Contribution en log-odds (> 0 : augmente le risque)")
    direction: Literal["increases_risk", "decreases_risk"]


class PredictionResponse(BaseModel):
    probability_default: float
    prediction: int = Field(..., description="1 = risque de défaut (au-dessus du seuil métier)")
    decision: Literal["high_risk", "low_risk"]
    threshold: float
    base_value: float = Field(..., description="E[f(x)] en log-odds")
    base_probability: float
    top_factors: list[Factor]
    explanation: str
    model_version: str


class BatchRequest(BaseModel):
    applications: list[CreditApplication] = Field(..., min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    predictions: list[PredictionResponse]


class NarrativeResponse(PredictionResponse):
    narrative: str
    narrative_source: Literal["llm", "template"]


# ------------------------------------------------------------ état du service
class ModelState:
    def __init__(self) -> None:
        self.model = None
        self.metadata: dict[str, Any] = {}
        self.model_uri: str = ""
        self.log_lock = threading.Lock()

    @property
    def version_label(self) -> str:
        return f"{self.metadata.get('model_name', 'credit-risk-xai')}@{self.metadata.get('trained_at', '?')}"


state = ModelState()


def load_model(model_uri: str | None = None) -> None:
    uri = model_uri or os.getenv("MODEL_URI", DEFAULT_MODEL_URI)
    if not uri.startswith(("models:/", "runs:/")) and not Path(uri).exists():
        raise RuntimeError(f"Modèle introuvable ({uri}). Lancez d'abord : python train.py")
    state.model, state.metadata = load_explainable_model(uri)
    state.model_uri = uri
    logger.info("Modèle chargé depuis %s", uri)


@asynccontextmanager
async def lifespan(_: FastAPI):
    if state.model is None:
        load_model()
    yield


app = FastAPI(
    title="Credit Default Risk – Explainable API",
    description="Prédiction du risque de défaut de crédit (XGBoost) avec explications SHAP locales et globales.",
    version="1.0.0",
    lifespan=lifespan,
)


def _log_predictions(applications: list[dict], results: list[dict]) -> None:
    """Journalise entrées + valeurs SHAP : matière première du monitoring de dérive."""
    if os.getenv("DISABLE_PREDICTION_LOG"):
        return
    path = Path(os.getenv("PREDICTION_LOG_PATH", config.PREDICTION_LOG_PATH))
    path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now(UTC).isoformat()
    with state.log_lock, open(path, "a", encoding="utf-8") as fh:
        for app_in, res in zip(applications, results, strict=True):
            record = {
                "timestamp": now,
                "model_version": state.version_label,
                "features": app_in,
                "probability_default": res["probability_default"],
                "prediction": res["prediction"],
                "shap_values": res["shap_values"],
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _predict(applications: list[CreditApplication]) -> list[dict[str, Any]]:
    rows = [a.model_dump() for a in applications]
    results = state.model.explain(pd.DataFrame(rows), top_k=config.TOP_K)
    _log_predictions(rows, results)
    out = []
    for res in results:
        out.append(
            {
                **res,
                "decision": "high_risk" if res["prediction"] == 1 else "low_risk",
                "explanation": template_narrative(res),
                "model_version": state.version_label,
            }
        )
    return out


def _to_response(res: dict[str, Any]) -> PredictionResponse:
    return PredictionResponse(**{k: v for k, v in res.items() if k in PredictionResponse.model_fields})


# ---------------------------------------------------------------- endpoints
@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok" if state.model is not None else "model_not_loaded",
        "model_uri": state.model_uri,
        "model_version": state.version_label,
    }


@app.get("/model/info")
def model_info(top: int = Query(10, ge=1, le=20)) -> dict[str, Any]:
    md = state.metadata
    return {
        "model_version": state.version_label,
        "model_uri": state.model_uri,
        "decision_threshold": md.get("threshold"),
        "metrics": md.get("metrics", {}),
        "global_importance": md.get("global_importance", [])[:top],
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(application: CreditApplication) -> PredictionResponse:
    return _to_response(_predict([application])[0])


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(batch: BatchRequest) -> BatchResponse:
    return BatchResponse(predictions=[_to_response(r) for r in _predict(batch.applications)])


@app.post("/explain/narrative", response_model=NarrativeResponse)
def explain_narrative(application: CreditApplication) -> NarrativeResponse:
    res = _predict([application])[0]
    narrative = generate_narrative(res)
    base = _to_response(res).model_dump()
    return NarrativeResponse(**base, narrative=narrative["text"], narrative_source=narrative["source"])


@app.get("/monitoring/drift")
def monitoring_drift(min_samples: int = Query(30, ge=10)) -> dict[str, Any]:
    from monitoring.psi import explanation_drift_report, load_prediction_log, load_reference

    path = Path(os.getenv("PREDICTION_LOG_PATH", config.PREDICTION_LOG_PATH))
    current_shap, _ = load_prediction_log(path)
    if len(current_shap) < min_samples:
        raise HTTPException(
            status_code=409,
            detail=f"{len(current_shap)} prédictions journalisées, {min_samples} requises pour un PSI fiable.",
        )
    reference_shap, _ = load_reference()
    return explanation_drift_report(reference_shap, current_shap)
