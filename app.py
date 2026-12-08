"""API FastAPI : prédiction du risque de défaut + explication SHAP.

Lancement : uvicorn app:app --reload   puis   http://127.0.0.1:8000 (interface web)
ou http://127.0.0.1:8000/docs (Swagger)

Le modèle est chargé depuis le Model Registry MLflow (`models:/credit-risk-xai@champion`)
ou, à défaut, depuis la copie locale `artifacts/model` (Docker, CI).
Chaque prédiction est journalisée (variables + valeurs SHAP) dans `logs/predictions.jsonl`
afin de surveiller la dérive des explications en production.
"""

from __future__ import annotations

import json
import os
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from credit_xai import config
from credit_xai.narrative import narrate
from credit_xai.pyfunc import load_credit_model
from monitoring.psi import drift_summary

L = config.CATEGORY_LEVELS
FRONTEND = Path(__file__).parent / "static" / "index.html"


class Applicant(BaseModel):
    checking_status: Literal[tuple(L["checking_status"])] = Field(..., description="Solde du compte courant (DM)")
    duration: int = Field(..., ge=1, le=120, description="Durée du crédit en mois")
    credit_history: Literal[tuple(L["credit_history"])]
    purpose: Literal[tuple(L["purpose"])]
    credit_amount: float = Field(..., gt=0, description="Montant demandé (DM)")
    savings_status: Literal[tuple(L["savings_status"])]
    employment: Literal[tuple(L["employment"])] = Field(..., description="Ancienneté dans l'emploi (années)")
    installment_commitment: int = Field(..., ge=1, le=4, description="Taux d'effort (1-4)")
    other_parties: Literal[tuple(L["other_parties"])]
    residence_since: int = Field(..., ge=1, le=4)
    property_magnitude: Literal[tuple(L["property_magnitude"])]
    age: int = Field(..., ge=18, le=100)
    other_payment_plans: Literal[tuple(L["other_payment_plans"])]
    housing: Literal[tuple(L["housing"])]
    existing_credits: int = Field(..., ge=1, le=10)
    job: Literal[tuple(L["job"])]
    num_dependents: int = Field(..., ge=0, le=10)
    own_telephone: Literal[tuple(L["own_telephone"])]

    model_config = {
        "json_schema_extra": {
            "example": {
                "checking_status": "<0", "duration": 48, "credit_history": "existing paid",
                "purpose": "radio/tv", "credit_amount": 5951, "savings_status": "<100",
                "employment": "1<=X<4", "installment_commitment": 2, "other_parties": "none",
                "residence_since": 2, "property_magnitude": "real estate", "age": 22,
                "other_payment_plans": "none", "housing": "own", "existing_credits": 1,
                "job": "skilled", "num_dependents": 1, "own_telephone": "none",
            }
        }
    }


class Factor(BaseModel):
    feature: str
    value: str | float | int
    shap_value: float
    impact: str


class Prediction(BaseModel):
    default_probability: float
    prediction: int
    decision: Literal["accord", "refus"]
    threshold: float
    base_value: float
    top_factors: list[Factor]
    model_version: str
    narrative: str | None = None
    narrative_source: str | None = None


class State:
    model = None
    metadata: dict = {}
    reference: pd.DataFrame | None = None
    model_uri: str = ""
    log_path: Path = config.LOGS_DIR / "predictions.jsonl"
    lock = threading.Lock()


state = State()


def load_model() -> None:
    uri = os.getenv("MODEL_URI")
    candidates = [uri] if uri else [
        f"models:/{config.REGISTERED_MODEL_NAME}@{config.CHAMPION_ALIAS}",
        str(config.LOCAL_MODEL_DIR),
    ]
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    errors = []
    for cand in candidates:
        try:
            state.model, state.metadata, state.reference = load_credit_model(cand)
            state.model_uri = cand
            return
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{cand}: {exc}")
    raise RuntimeError("Aucun modèle chargeable. Lancez `python train.py`.\n" + "\n".join(errors))


@asynccontextmanager
async def lifespan(_: FastAPI):
    state.log_path = Path(os.getenv("PREDICTION_LOG", str(config.LOGS_DIR / "predictions.jsonl")))
    load_model()
    yield


app = FastAPI(
    title="Credit Risk XAI API",
    description="Prédiction du risque de défaut de crédit avec explications SHAP (top-3 facteurs).",
    version="1.0.0",
    lifespan=lifespan,
)


def _log_predictions(df: pd.DataFrame, results: list[dict]) -> None:
    ts = datetime.now(timezone.utc).isoformat()
    state.log_path.parent.mkdir(parents=True, exist_ok=True)
    with state.lock, state.log_path.open("a", encoding="utf-8") as fh:
        for (_, row), r in zip(df.iterrows(), results, strict=True):
            rec = {"timestamp": ts, "model_uri": state.model_uri, **row.to_dict(),
                   config.PROBA_COL: r["default_probability"]}
            rec.update({config.SHAP_PREFIX + k: v for k, v in r["shap_values"].items()})
            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")


def _predict(applicants: list[Applicant], with_narrative: bool = False) -> list[Prediction]:
    df = pd.DataFrame([a.model_dump() for a in applicants])[config.FEATURES]
    results = state.model.explain(df)
    _log_predictions(df, results)
    out = []
    for r in results:
        text, source = narrate(r) if with_narrative else (None, None)
        out.append(Prediction(**{k: v for k, v in r.items() if k != "shap_values"},
                              model_version=state.model_uri, narrative=text, narrative_source=source))
    return out


@app.get("/", include_in_schema=False)
def frontend():
    """Interface web : formulaire de prédiction, explication globale et monitoring."""
    return FileResponse(FRONTEND)


@app.get("/health")
def health():
    return {"status": "ok", "model_uri": state.model_uri,
            "threshold": state.model.threshold if state.model else None}


@app.post("/predict", response_model=Prediction)
def predict(
    applicant: Applicant,
    narrative: bool = Query(False, description="Ajouter une explication en langage naturel (XAI + GenAI)"),
):
    """Prédiction + top-3 facteurs SHAP pour un demandeur."""
    return _predict([applicant], with_narrative=narrative)[0]


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(applicants: list[Applicant]):
    if not applicants or len(applicants) > 1000:
        raise HTTPException(422, "Entre 1 et 1000 demandeurs par lot.")
    return _predict(applicants)


@app.get("/explain/global")
def explain_global():
    """Importance globale (mean |SHAP|) calculée à l'entraînement de cette version."""
    return {"model_uri": state.model_uri, "base_value": state.metadata.get("base_value"),
            "global_importance": state.metadata.get("global_importance"),
            "excluded_sensitive_features": state.metadata.get("excluded_sensitive_features")}


@app.get("/monitoring/drift")
def monitoring_drift(last_n: int = Query(500, ge=20, le=100_000)):
    """PSI entre les SHAP de production (journal) et la référence du modèle."""
    if not state.log_path.exists():
        raise HTTPException(404, "Aucune prédiction journalisée pour le moment.")
    cur = pd.read_json(state.log_path, lines=True).tail(last_n)
    if len(cur) < 20:
        raise HTTPException(409, f"Pas assez de prédictions ({len(cur)} < 20).")
    ref_X, ref_shap, ref_p = config.split_reference(state.reference)
    cur_X, cur_shap, cur_p = config.split_reference(cur)
    return drift_summary(ref_shap, cur_shap, ref_X, cur_X, ref_p, cur_p)
