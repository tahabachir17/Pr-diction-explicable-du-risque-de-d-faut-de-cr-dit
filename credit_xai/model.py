"""Construction du pipeline et wrapper MLflow pyfunc « modèle + explainer »."""

from __future__ import annotations

import json
from typing import Any

import joblib
import mlflow
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from xgboost import XGBClassifier

from credit_xai import config
from credit_xai.data import coerce_types
from credit_xai.explain import ExplainableCreditModel

SHAP_PREFIX = "shap__"


def build_pipeline(params: dict[str, Any] | None = None) -> Pipeline:
    """Pré-traitement + XGBoost.

    Les variables catégorielles sont encodées en ordinal (une colonne par variable) :
    on obtient ainsi **une valeur SHAP par variable métier**, directement lisible,
    au lieu de valeurs éclatées sur des dizaines de colonnes one-hot.
    """
    preprocess = ColumnTransformer(
        [
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                config.CATEGORICAL_FEATURES,
            ),
            ("num", "passthrough", config.NUMERICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    model = XGBClassifier(**(params or config.DEFAULT_PARAMS))
    return Pipeline([("preprocess", preprocess), ("model", model)])


class CreditRiskPyfunc(mlflow.pyfunc.PythonModel):
    """Modèle MLflow qui embarque le pipeline **et** son TreeExplainer.

    `predict` retourne, pour chaque demande : probabilité de défaut, décision,
    valeur de base et une colonne `shap__<variable>` par variable. L'explainer est
    ainsi versionné dans le Model Registry avec le modèle qu'il explique.
    """

    def load_context(self, context) -> None:
        pipeline = joblib.load(context.artifacts["pipeline"])
        explainer = joblib.load(context.artifacts["explainer"])
        with open(context.artifacts["metadata"], encoding="utf-8") as fh:
            self.metadata = json.load(fh)
        self.model = ExplainableCreditModel(pipeline, self.metadata["threshold"], explainer)

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        X = coerce_types(pd.DataFrame(model_input))
        proba = self.model.predict_proba(X)
        values = self.model.shap_values(X)
        out = pd.DataFrame(
            {
                "probability_default": proba,
                "prediction": (proba >= self.model.threshold).astype(int),
                "base_value": self.model.base_value,
            },
            index=X.index,
        )
        for j, feature in enumerate(self.model.feature_names):
            out[f"{SHAP_PREFIX}{feature}"] = values[:, j]
        return out


def load_explainable_model(model_uri: str) -> tuple[ExplainableCreditModel, dict[str, Any]]:
    """Charge un modèle pyfunc (chemin local ou `models:/name@alias`) et ses métadonnées."""
    pyfunc_model = mlflow.pyfunc.load_model(model_uri)
    wrapper: CreditRiskPyfunc = pyfunc_model.unwrap_python_model()
    return wrapper.model, wrapper.metadata
