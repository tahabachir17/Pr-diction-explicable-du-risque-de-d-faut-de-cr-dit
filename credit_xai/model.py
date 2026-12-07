"""Modèle XGBoost + explainer SHAP, encapsulés dans un objet unique.

`CreditRiskModel` regroupe le pipeline de prétraitement, le classifieur, le
`shap.TreeExplainer` et le seuil de décision. C'est cet objet qui est consigné
dans MLflow (via un modèle pyfunc) : le modèle et son explainer voyagent ensemble,
ce qui garantit que l'API explique exactement la version qu'elle sert.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from xgboost import XGBClassifier

from credit_xai import config

DEFAULT_PARAMS = {
    "n_estimators": 300,
    "max_depth": 3,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 2,
    "reg_lambda": 1.0,
}


def build_pipeline(params: dict | None = None) -> Pipeline:
    """Encodage ordinal des catégorielles (1 colonne = 1 valeur SHAP) + XGBoost.

    On évite volontairement le one-hot : chaque variable d'origine reçoit une
    seule contribution SHAP, ce qui rend les explications directement lisibles.
    """
    params = {**DEFAULT_PARAMS, **(params or {})}
    encoder = OrdinalEncoder(
        categories=[config.CATEGORY_LEVELS[c] for c in config.CATEGORICAL_FEATURES],
        handle_unknown="use_encoded_value",
        unknown_value=np.nan,
    )
    prep = ColumnTransformer(
        [("cat", encoder, config.CATEGORICAL_FEATURES),
         ("num", "passthrough", config.NUMERICAL_FEATURES)],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    clf = XGBClassifier(
        **params,
        objective="binary:logistic",
        eval_metric="auc",
        random_state=config.RANDOM_STATE,
        n_jobs=1,
    )
    return Pipeline([("prep", prep), ("clf", clf)])


def _fmt_value(v) -> str | float | int:
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    return v


@dataclass
class CreditRiskModel:
    pipeline: Pipeline
    threshold: float = 0.5
    explainer: shap.TreeExplainer | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.explainer is None:
            # TreeExplainer exact (pas de données de fond nécessaires) ; sortie en log-odds.
            self.explainer = shap.TreeExplainer(self.pipeline.named_steps["clf"])

    # --- helpers --------------------------------------------------------------
    @property
    def feature_names(self) -> list[str]:
        return list(config.FEATURES)

    @property
    def expected_value(self) -> float:
        ev = self.explainer.expected_value
        return float(np.ravel(ev)[0])

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        Xt = self.pipeline.named_steps["prep"].transform(X[config.FEATURES])
        return Xt[config.FEATURES].astype(float)

    # --- prédiction -----------------------------------------------------------
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(X[config.FEATURES])[:, 1]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X) >= self.threshold).astype(int)

    # --- explication ----------------------------------------------------------
    def shap_values(self, X: pd.DataFrame) -> pd.DataFrame:
        """Valeurs SHAP (espace log-odds), une colonne par variable d'origine."""
        values = self.explainer.shap_values(self.transform(X))
        values = np.asarray(values)
        if values.ndim == 3:  # certaines versions renvoient (n, f, classes)
            values = values[..., -1]
        return pd.DataFrame(values, columns=config.FEATURES, index=X.index)

    def explain(self, X: pd.DataFrame, top_k: int = config.TOP_K) -> list[dict]:
        """Prédiction + top-k facteurs SHAP pour chaque ligne."""
        proba = self.predict_proba(X)
        shap_df = self.shap_values(X)
        results = []
        for i, (idx, row) in enumerate(shap_df.iterrows()):
            order = row.abs().sort_values(ascending=False).index[:top_k]
            factors = [
                {
                    "feature": f,
                    "value": _fmt_value(X.loc[idx, f]),
                    "shap_value": round(float(row[f]), 6),
                    "impact": "augmente le risque" if row[f] > 0 else "diminue le risque",
                }
                for f in order
            ]
            p = float(proba[i])
            results.append(
                {
                    "default_probability": round(p, 6),
                    "prediction": int(p >= self.threshold),
                    "decision": "refus" if p >= self.threshold else "accord",
                    "threshold": round(self.threshold, 4),
                    "base_value": round(self.expected_value, 6),
                    "top_factors": factors,
                    "shap_values": {k: round(float(v), 6) for k, v in row.items()},
                }
            )
        return results

    def global_importance(self, X: pd.DataFrame) -> pd.Series:
        """Importance globale = moyenne des |SHAP| sur X, triée."""
        return self.shap_values(X).abs().mean().sort_values(ascending=False)
