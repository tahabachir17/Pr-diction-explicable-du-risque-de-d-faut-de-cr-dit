"""Figures SHAP (explicabilité globale et locale)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402


def _save(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close("all")
    return path


def summary_beeswarm(shap_df: pd.DataFrame, X_enc: pd.DataFrame, path: Path) -> Path:
    shap.summary_plot(shap_df.values, X_enc, show=False, max_display=18)
    plt.title("SHAP summary (beeswarm) – contribution au risque de défaut (log-odds)")
    return _save(path)


def importance_bar(importance: pd.Series, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 6))
    imp = importance.sort_values()
    ax.barh(imp.index, imp.values, color="#3b6ea5")
    ax.set_xlabel("mean(|SHAP|)  (log-odds)")
    ax.set_title("Importance globale des variables (SHAP)")
    return _save(path)


def dependence(feature: str, shap_df: pd.DataFrame, X_enc: pd.DataFrame, path: Path) -> Path:
    shap.dependence_plot(feature, shap_df.values, X_enc, show=False, interaction_index=None)
    plt.title(f"SHAP dependence – {feature}")
    return _save(path)


def waterfall(shap_row: pd.Series, x_raw_row: pd.Series, base_value: float, path: Path) -> Path:
    expl = shap.Explanation(
        values=shap_row.values.astype(float),
        base_values=base_value,
        data=np.array([str(v) for v in x_raw_row[shap_row.index].values], dtype=object),
        feature_names=list(shap_row.index),
    )
    shap.plots.waterfall(expl, max_display=10, show=False)
    plt.title("Explication locale (waterfall) – un demandeur")
    return _save(path)


def psi_bar(psi: pd.Series, warning: float, alert: float, title: str, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 6))
    s = psi.sort_values()
    colors = ["#c0392b" if v >= alert else "#e67e22" if v >= warning else "#27ae60" for v in s.values]
    ax.barh(s.index, s.values, color=colors)
    ax.axvline(warning, ls="--", color="#e67e22", label=f"alerte modérée ({warning})")
    ax.axvline(alert, ls="--", color="#c0392b", label=f"dérive significative ({alert})")
    ax.set_xlabel("PSI")
    ax.set_title(title)
    ax.legend(loc="lower right")
    return _save(path)
