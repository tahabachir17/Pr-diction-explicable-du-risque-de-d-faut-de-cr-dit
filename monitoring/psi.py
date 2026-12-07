"""Population Stability Index (PSI) appliqué aux valeurs SHAP et aux variables.

PSI = Σ (p_cur - p_ref) · ln(p_cur / p_ref), sur des classes définies par les
quantiles de la distribution de référence.

Interprétation usuelle : < 0.10 stable ; 0.10–0.25 dérive modérée ; > 0.25 dérive
significative. Appliqué aux valeurs SHAP, le PSI détecte un changement de la
*manière dont le modèle raisonne* (et pas seulement des données d'entrée).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from credit_xai import config

EPS = 1e-4


def psi(reference, current, bins: int = 10) -> float:
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")

    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        # référence constante (ex. variable jamais utilisée par les arbres) :
        # trois classes « < c », « = c », « > c » pour détecter tout déplacement
        c, tol = edges[0], 1e-9 * max(1.0, abs(edges[0]))
        edges = np.array([-np.inf, c - tol, c + tol, np.inf])
    else:
        # classes ouvertes aux extrémités pour capter les valeurs hors plage
        edges[0], edges[-1] = -np.inf, np.inf

    ref_pct = np.histogram(ref, edges)[0] / len(ref)
    cur_pct = np.histogram(cur, edges)[0] / len(cur)
    ref_pct = np.clip(ref_pct, EPS, None)
    cur_pct = np.clip(cur_pct, EPS, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def psi_status(value: float) -> str:
    if np.isnan(value):
        return "n/a"
    if value >= config.PSI_ALERT:
        return "drift"
    if value >= config.PSI_WARNING:
        return "warning"
    return "stable"


def psi_table(reference: pd.DataFrame, current: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    cols = [c for c in reference.columns if c in current.columns]
    rows = []
    for c in cols:
        v = psi(reference[c], current[c], bins=bins)
        rows.append({"feature": c, "psi": v, "status": psi_status(v)})
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def importance_rank_shift(ref_shap: pd.DataFrame, cur_shap: pd.DataFrame, top_k: int = 5) -> dict:
    """Compare le classement global des variables (mean |SHAP|) entre deux périodes."""
    ref_imp = ref_shap.abs().mean().sort_values(ascending=False)
    cur_imp = cur_shap.abs().mean().reindex(ref_imp.index)
    rho = float(spearmanr(ref_imp.values, cur_imp.values).statistic)
    ref_top = list(ref_imp.index[:top_k])
    cur_top = list(cur_imp.sort_values(ascending=False).index[:top_k])
    return {
        "spearman_rank_correlation": rho,
        f"reference_top{top_k}": ref_top,
        f"current_top{top_k}": cur_top,
        "top_k_overlap": len(set(ref_top) & set(cur_top)) / top_k,
    }


def drift_summary(ref_shap: pd.DataFrame, cur_shap: pd.DataFrame,
                  ref_X: pd.DataFrame | None = None, cur_X: pd.DataFrame | None = None,
                  ref_proba=None, cur_proba=None) -> dict:
    """Rapport complet : PSI sur SHAP, sur variables numériques, sur le score."""
    shap_psi = psi_table(ref_shap, cur_shap)
    out = {
        "n_reference": int(len(ref_shap)),
        "n_current": int(len(cur_shap)),
        "shap_psi": shap_psi.to_dict(orient="records"),
        "max_shap_psi": float(shap_psi["psi"].max()),
        "n_features_shap_drift": int((shap_psi["status"] == "drift").sum()),
        "n_features_shap_warning": int((shap_psi["status"] == "warning").sum()),
        "importance_shift": importance_rank_shift(ref_shap, cur_shap),
    }
    if ref_X is not None and cur_X is not None:
        num = [c for c in config.NUMERICAL_FEATURES if c in ref_X and c in cur_X]
        out["feature_psi"] = psi_table(ref_X[num], cur_X[num]).to_dict(orient="records")
    if ref_proba is not None and cur_proba is not None:
        v = psi(ref_proba, cur_proba)
        out["score_psi"] = {"psi": v, "status": psi_status(v)}
    out["overall_status"] = (
        "drift" if out["n_features_shap_drift"] > 0
        else "warning" if out["n_features_shap_warning"] > 0
        else "stable"
    )
    return out
