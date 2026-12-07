"""Explicabilité : modèle + TreeExplainer SHAP réunis dans un seul objet.

Les valeurs SHAP sont exprimées dans l'espace **log-odds** (marge brute de XGBoost) :
    logit(P(défaut)) = base_value + somme(valeurs SHAP)
C'est l'espace dans lequel TreeExplainer est exact (propriété d'additivité).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

from credit_xai import config
from credit_xai.data import coerce_types


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


class ExplainableCreditModel:
    """Pipeline scikit-learn (pré-traitement + XGBoost) couplé à son TreeExplainer."""

    def __init__(
        self,
        pipeline: Pipeline,
        threshold: float = 0.5,
        explainer: shap.TreeExplainer | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.threshold = float(threshold)
        self.explainer = explainer or shap.TreeExplainer(pipeline.named_steps["model"])

    # ------------------------------------------------------------------ infos
    @property
    def feature_names(self) -> list[str]:
        return list(self.pipeline.named_steps["preprocess"].get_feature_names_out())

    @property
    def base_value(self) -> float:
        """Valeur de base E[f(x)] en log-odds (prédiction moyenne du modèle)."""
        return float(np.ravel(self.explainer.expected_value)[0])

    # ------------------------------------------------------------- prédiction
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.pipeline.named_steps["preprocess"].transform(coerce_types(X))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Probabilité de défaut (classe 1)."""
        return self.pipeline.predict_proba(coerce_types(X))[:, 1]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X) >= self.threshold).astype(int)

    def shap_values(self, X: pd.DataFrame) -> np.ndarray:
        """Matrice (n_observations, n_features) des contributions SHAP en log-odds."""
        values = self.explainer.shap_values(self.transform(X))
        return np.asarray(values, dtype=float)

    def shap_frame(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(self.shap_values(X), columns=self.feature_names, index=X.index)

    # ------------------------------------------------------------ explication
    def explain(self, X: pd.DataFrame, top_k: int = config.TOP_K) -> list[dict[str, Any]]:
        """Prédiction + explication locale complète pour chaque ligne de X."""
        X = coerce_types(X)
        proba = self.predict_proba(X)
        values = self.shap_values(X)
        results = []
        for i in range(len(X)):
            raw = X.iloc[i]
            contributions = dict(zip(self.feature_names, values[i].tolist(), strict=True))
            results.append(
                {
                    "probability_default": float(proba[i]),
                    "prediction": int(proba[i] >= self.threshold),
                    "threshold": self.threshold,
                    "base_value": self.base_value,
                    "base_probability": float(_sigmoid(np.array(self.base_value))),
                    "shap_values": contributions,
                    "top_factors": top_factors(contributions, raw.to_dict(), top_k),
                }
            )
        return results


def top_factors(
    contributions: dict[str, float], raw_values: dict[str, Any], top_k: int = config.TOP_K
) -> list[dict[str, Any]]:
    """Les k variables dont la contribution SHAP absolue est la plus forte."""
    ranked = sorted(contributions.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_k]
    factors = []
    for rank, (feature, value) in enumerate(ranked, start=1):
        raw = raw_values.get(feature)
        if isinstance(raw, float) and raw.is_integer():
            raw = int(raw)
        factors.append(
            {
                "rank": rank,
                "feature": feature,
                "label": config.FEATURE_LABELS.get(feature, feature),
                "value": raw,
                "shap_value": round(float(value), 6),
                "direction": "increases_risk" if value > 0 else "decreases_risk",
            }
        )
    return factors


def template_narrative(result: dict[str, Any]) -> str:
    """Explication textuelle déterministe (sans LLM) d'une prédiction."""
    proba = result["probability_default"]
    decision = (
        "risque élevé de défaut (dossier à refuser ou à revoir)"
        if result["prediction"] == 1
        else "risque acceptable (dossier favorable)"
    )
    parts = [
        f"Probabilité de défaut estimée : {proba:.1%} (seuil de décision {result['threshold']:.0%}, "
        f"moyenne du portefeuille {result['base_probability']:.1%}) → {decision}."
    ]
    phrases = []
    for f in result["top_factors"]:
        sens = "augmente" if f["direction"] == "increases_risk" else "réduit"
        phrases.append(f"« {f['label']} = {f['value']} » {sens} le risque (contribution SHAP {f['shap_value']:+.3f})")
    parts.append("Principaux facteurs : " + " ; ".join(phrases) + ".")
    return " ".join(parts)


def global_importance(shap_values: np.ndarray, feature_names: list[str]) -> pd.DataFrame:
    """Importance globale = moyenne des |SHAP| sur un échantillon (explication globale)."""
    sv = np.asarray(shap_values)
    df = pd.DataFrame(
        {
            "feature": feature_names,
            "label": [config.FEATURE_LABELS.get(f, f) for f in feature_names],
            "mean_abs_shap": np.abs(sv).mean(axis=0),
            "mean_shap": sv.mean(axis=0),
        }
    )
    df = df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    return df


def additivity_error(model: ExplainableCreditModel, X: pd.DataFrame) -> float:
    """Erreur max |base + somme(SHAP) - logit(p)| : doit être ~0 (propriété d'efficience)."""
    values = model.shap_values(X)
    return float(np.max(np.abs(model.base_value + values.sum(axis=1) - _logit(model.predict_proba(X)))))
