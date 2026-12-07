"""Wrapper MLflow pyfunc : le modèle et son explainer SHAP sont consignés ensemble."""

from __future__ import annotations

import json

import joblib
import mlflow.pyfunc
import pandas as pd


class CreditRiskPyfunc(mlflow.pyfunc.PythonModel):
    """`predict` renvoie probabilité, décision et top-3 facteurs SHAP (JSON)."""

    def load_context(self, context):
        from credit_xai.model import CreditRiskModel

        pipeline = joblib.load(context.artifacts["pipeline"])
        explainer = joblib.load(context.artifacts["explainer"])
        with open(context.artifacts["metadata"], encoding="utf-8") as fh:
            self.metadata = json.load(fh)
        # La référence SHAP (jeu de test) voyage avec la version du modèle :
        # le monitoring compare toujours la production à SA propre référence.
        self.reference = pd.read_parquet(context.artifacts["reference"])
        self.model = CreditRiskModel(
            pipeline=pipeline, threshold=self.metadata["threshold"], explainer=explainer
        )

    def predict(self, context, model_input, params=None):
        df = pd.DataFrame(model_input)
        results = self.model.explain(df)
        return pd.DataFrame(
            {
                "default_probability": [r["default_probability"] for r in results],
                "prediction": [r["prediction"] for r in results],
                "top_factors": [json.dumps(r["top_factors"], ensure_ascii=False) for r in results],
            }
        )


def load_credit_model(model_uri: str):
    """Charge un modèle pyfunc et renvoie (CreditRiskModel, metadata, reference)."""
    pyfunc_model = mlflow.pyfunc.load_model(model_uri)
    wrapper = pyfunc_model.unwrap_python_model()
    return wrapper.model, wrapper.metadata, wrapper.reference
