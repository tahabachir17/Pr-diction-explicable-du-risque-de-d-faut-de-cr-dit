"""Configuration centrale : chemins, schéma des données, noms MLflow."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "german.data"
CSV_DATA_PATH = DATA_DIR / "german_credit.csv"
ARTIFACTS_DIR = ROOT / "artifacts"
LOCAL_MODEL_DIR = ARTIFACTS_DIR / "model"
REPORTS_DIR = ROOT / "reports"
LOGS_DIR = ROOT / "logs"

UCI_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data"

# --- MLflow -----------------------------------------------------------------
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
EXPERIMENT_NAME = "credit-risk-xai"
REGISTERED_MODEL_NAME = "credit-risk-xai"
CHAMPION_ALIAS = "champion"

# --- Schéma du German Credit Dataset (UCI Statlog) --------------------------
TARGET = "default"  # 1 = mauvais payeur (classe 2 dans l'UCI), 0 = bon payeur
RANDOM_STATE = 42

# Ordre des 20 attributs dans german.data
RAW_COLUMNS = [
    "checking_status", "duration", "credit_history", "purpose", "credit_amount",
    "savings_status", "employment", "installment_commitment", "personal_status",
    "other_parties", "residence_since", "property_magnitude", "age",
    "other_payment_plans", "housing", "existing_credits", "job", "num_dependents",
    "own_telephone", "foreign_worker", "class",
]

# Décodage des codes UCI en libellés lisibles. L'ordre des listes définit l'encodage
# ordinal (ordre naturel pour les variables ordonnées).
CODEBOOK: dict[str, dict[str, str]] = {
    "checking_status": {"A11": "<0", "A12": "0<=X<200", "A13": ">=200", "A14": "no checking"},
    "credit_history": {
        "A30": "no credits/all paid", "A31": "all paid at this bank", "A32": "existing paid",
        "A33": "delayed previously", "A34": "critical/other existing credit",
    },
    "purpose": {
        "A40": "new car", "A41": "used car", "A42": "furniture/equipment", "A43": "radio/tv",
        "A44": "domestic appliance", "A45": "repairs", "A46": "education", "A47": "vacation",
        "A48": "retraining", "A49": "business", "A410": "other",
    },
    "savings_status": {
        "A61": "<100", "A62": "100<=X<500", "A63": "500<=X<1000", "A64": ">=1000",
        "A65": "unknown/none",
    },
    "employment": {"A71": "unemployed", "A72": "<1", "A73": "1<=X<4", "A74": "4<=X<7", "A75": ">=7"},
    "personal_status": {
        "A91": "male div/sep", "A92": "female div/dep/mar", "A93": "male single",
        "A94": "male mar/wid", "A95": "female single",
    },
    "other_parties": {"A101": "none", "A102": "co applicant", "A103": "guarantor"},
    "property_magnitude": {
        "A121": "real estate", "A122": "life insurance", "A123": "car", "A124": "no known property",
    },
    "other_payment_plans": {"A141": "bank", "A142": "stores", "A143": "none"},
    "housing": {"A151": "rent", "A152": "own", "A153": "for free"},
    "job": {
        "A171": "unemp/unskilled non res", "A172": "unskilled resident", "A173": "skilled",
        "A174": "high qualif/self emp/mgmt",
    },
    "own_telephone": {"A191": "none", "A192": "yes"},
    "foreign_worker": {"A201": "yes", "A202": "no"},
}

# Attributs sensibles exclus du modèle (sexe/situation familiale, nationalité) :
# choix de conception pour limiter la discrimination directe (cf. rapport).
SENSITIVE_FEATURES = ["personal_status", "foreign_worker"]

CATEGORICAL_FEATURES = [
    "checking_status", "credit_history", "purpose", "savings_status", "employment",
    "other_parties", "property_magnitude", "other_payment_plans", "housing", "job",
    "own_telephone",
]
NUMERICAL_FEATURES = [
    "duration", "credit_amount", "installment_commitment", "residence_since", "age",
    "existing_credits", "num_dependents",
]
FEATURES = CATEGORICAL_FEATURES + NUMERICAL_FEATURES

CATEGORY_LEVELS: dict[str, list[str]] = {c: list(CODEBOOK[c].values()) for c in CATEGORICAL_FEATURES}

# Matrice de coût du German Credit : accorder un crédit à un mauvais payeur (FN)
# coûte 5 fois plus que refuser un bon payeur (FP).
COST_FN = 5.0
COST_FP = 1.0

# Seuils PSI usuels (industrie bancaire)
PSI_WARNING = 0.10
PSI_ALERT = 0.25

TOP_K = 3

# Préfixe des colonnes SHAP dans les tables de référence / production
SHAP_PREFIX = "shap__"
PROBA_COL = "default_probability"


def split_reference(df):
    """Sépare une table (variables + shap__* + proba) en (X, shap, proba)."""
    shap_cols = [c for c in df.columns if c.startswith(SHAP_PREFIX)]
    shap_df = df[shap_cols].rename(columns=lambda c: c[len(SHAP_PREFIX):])
    X = df[[c for c in FEATURES if c in df.columns]]
    proba = df[PROBA_COL] if PROBA_COL in df.columns else None
    return X, shap_df, proba
