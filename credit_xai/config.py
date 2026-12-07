"""Configuration centrale du projet (chemins, variables, constantes MLOps)."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = Path(os.getenv("DATA_PATH", ROOT / "data" / "german_credit.csv"))
ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", ROOT / "artifacts"))
FIGURES_DIR = ROOT / "reports" / "figures"

# --- MLflow -----------------------------------------------------------------
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT", "credit-default-xai")
MONITORING_EXPERIMENT_NAME = "credit-default-xai-monitoring"
REGISTERED_MODEL_NAME = os.getenv("REGISTERED_MODEL_NAME", "credit-risk-xai")
CHAMPION_ALIAS = "champion"

# Quality gate : le modèle n'obtient l'alias "champion" que s'il dépasse ce seuil.
MIN_TEST_AUC = float(os.getenv("MIN_TEST_AUC", "0.70"))

# --- Données ----------------------------------------------------------------
TARGET = "class"
POSITIVE_CLASS = "bad"  # 1 = défaut de paiement
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Matrice de coût du German Credit Dataset (Hofmann, UCI) :
# accorder un crédit à un mauvais payeur coûte 5, refuser un bon payeur coûte 1.
COST_FALSE_NEGATIVE = 5.0
COST_FALSE_POSITIVE = 1.0

NUMERICAL_FEATURES = [
    "duration",
    "credit_amount",
    "installment_commitment",
    "residence_since",
    "age",
    "existing_credits",
    "num_dependents",
]

CATEGORICAL_FEATURES = [
    "checking_status",
    "credit_history",
    "purpose",
    "savings_status",
    "employment",
    "personal_status",
    "other_parties",
    "property_magnitude",
    "other_payment_plans",
    "housing",
    "job",
    "own_telephone",
    "foreign_worker",
]

# Ordre des colonnes en entrée du modèle (après pré-traitement).
MODEL_FEATURES = CATEGORICAL_FEATURES + NUMERICAL_FEATURES

# Libellés lisibles (français) pour les explications.
FEATURE_LABELS = {
    "checking_status": "Solde du compte courant",
    "duration": "Durée du crédit (mois)",
    "credit_history": "Historique de crédit",
    "purpose": "Objet du crédit",
    "credit_amount": "Montant du crédit",
    "savings_status": "Épargne",
    "employment": "Ancienneté dans l'emploi",
    "installment_commitment": "Taux d'effort (mensualité / revenu)",
    "personal_status": "Situation personnelle",
    "other_parties": "Co-emprunteur / garant",
    "residence_since": "Ancienneté de résidence",
    "property_magnitude": "Patrimoine",
    "age": "Âge",
    "other_payment_plans": "Autres plans de paiement",
    "housing": "Logement",
    "existing_credits": "Crédits en cours",
    "job": "Catégorie d'emploi",
    "num_dependents": "Personnes à charge",
    "own_telephone": "Téléphone",
    "foreign_worker": "Travailleur étranger",
}

# --- Hyperparamètres XGBoost par défaut --------------------------------------
DEFAULT_PARAMS = {
    "n_estimators": 300,
    "max_depth": 3,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 2,
    "reg_lambda": 1.0,
    "eval_metric": "auc",
    "random_state": RANDOM_STATE,
    "n_jobs": 1,  # résultats strictement reproductibles
}

TOP_K = 3

# --- Monitoring -------------------------------------------------------------
PREDICTION_LOG_PATH = Path(os.getenv("PREDICTION_LOG_PATH", ROOT / "monitoring" / "logs" / "predictions.jsonl"))
PSI_THRESHOLD_WARNING = 0.10
PSI_THRESHOLD_ALERT = 0.25
