"""Rapports Evidently (API ≥ 0.7) : dérive des valeurs SHAP (méthode PSI) et des variables d'entrée."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import pandas as pd

from credit_xai import config

warnings.filterwarnings("ignore")


def _summary(snapshot) -> dict[str, Any]:
    """Extrait du snapshot : nombre/part de colonnes en dérive et score par colonne."""
    out: dict[str, Any] = {"columns": {}}
    for metric in snapshot.dict()["metrics"]:
        kind = metric["config"]["type"]
        if kind.endswith("DriftedColumnsCount"):
            out["n_drifted_columns"] = int(metric["value"]["count"])
            out["share_drifted_columns"] = float(metric["value"]["share"])
            out["threshold"] = metric["config"].get("threshold")
        elif kind.endswith("ValueDrift"):
            out["columns"][metric["config"]["column"]] = {
                "method": metric["config"].get("method"),
                "score": float(metric["value"]),
            }
    out["n_columns"] = len(out["columns"])
    return out


def build_reports(
    reference_shap: pd.DataFrame,
    current_shap: pd.DataFrame,
    reference_features: pd.DataFrame,
    current_features: pd.DataFrame,
    out_dir: Path,
    name: str,
) -> dict[str, Any]:
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Dérive des explications : PSI sur chaque colonne SHAP (même seuil que le PSI maison).
    shap_cols = list(reference_shap.columns)
    shap_def = DataDefinition(numerical_columns=shap_cols)
    shap_snapshot = Report([DataDriftPreset(method="psi", threshold=config.PSI_THRESHOLD_WARNING)]).run(
        reference_data=Dataset.from_pandas(reference_shap[shap_cols], data_definition=shap_def),
        current_data=Dataset.from_pandas(current_shap[shap_cols], data_definition=shap_def),
    )
    shap_path = out_dir / f"evidently_shap_drift_{name}.html"
    shap_snapshot.save_html(str(shap_path))

    # 2) Dérive des données d'entrée : tests statistiques par défaut d'Evidently.
    feat_def = DataDefinition(
        numerical_columns=config.NUMERICAL_FEATURES, categorical_columns=config.CATEGORICAL_FEATURES
    )
    cols = config.CATEGORICAL_FEATURES + config.NUMERICAL_FEATURES
    data_snapshot = Report([DataDriftPreset()]).run(
        reference_data=Dataset.from_pandas(reference_features[cols].copy(), data_definition=feat_def),
        current_data=Dataset.from_pandas(current_features[cols].copy(), data_definition=feat_def),
    )
    data_path = out_dir / f"evidently_data_drift_{name}.html"
    data_snapshot.save_html(str(data_path))

    return {
        "shap": {"html": str(shap_path.relative_to(config.ROOT)), **_summary(shap_snapshot)},
        "data": {"html": str(data_path.relative_to(config.ROOT)), **_summary(data_snapshot)},
    }
