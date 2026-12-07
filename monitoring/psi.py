"""Population Stability Index (PSI) appliqué aux valeurs SHAP (dérive des explications).

PSI = Σ (p_cur - p_ref) · ln(p_cur / p_ref), calculé sur des classes (bins) définies par les
quantiles de la distribution de référence.

Interprétation usuelle (industrie du crédit) :
    PSI < 0.10        stable
    0.10 ≤ PSI < 0.25 dérive modérée (à surveiller)
    PSI ≥ 0.25        dérive significative (alerte)

Pourquoi surveiller les SHAP et pas seulement les entrées ? Une dérive des explications
signale que le modèle *raisonne* différemment sur la population servie (autres variables
décisives, contributions qui changent de signe ou d'amplitude), ce qui touche directement
l'auditabilité des décisions, même quand la dérive des entrées est faible ou diffuse.

Plancher de bruit : même sans aucune dérive, le PSI estimé sur des échantillons finis est
positif. Sous H0, PSI · N_eff suit approximativement un χ²(B-1) avec N_eff = N·M/(N+M).
Une variable n'est signalée que si son PSI dépasse aussi le quantile 99 % de ce bruit,
ce qui évite les fausses alertes quand la référence ou le lot courant sont petits.

CLI : python -m monitoring.psi --current monitoring/logs/predictions.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2, spearmanr

from credit_xai import config

EPS = 1e-4


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10, return_bins: bool = False):
    """PSI d'une variable continue, classes = quantiles de la référence."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    if len(reference) == 0 or len(current) == 0:
        raise ValueError("Les échantillons de référence et courant doivent être non vides.")
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:  # distribution constante
        value = 0.0 if np.allclose(current, reference[0]) else float("inf")
        return (value, 1) if return_bins else value
    edges[0], edges[-1] = -np.inf, np.inf
    ref_pct = np.histogram(reference, edges)[0] / len(reference)
    cur_pct = np.histogram(current, edges)[0] / len(current)
    ref_pct = np.clip(ref_pct, EPS, None)
    cur_pct = np.clip(cur_pct, EPS, None)
    value = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return (value, len(edges) - 1) if return_bins else value


def noise_threshold(n_reference: int, n_current: int, n_bins: int, quantile: float = 0.99) -> float:
    """PSI au-dessous duquel l'écart est compatible avec le seul bruit d'échantillonnage."""
    if n_bins < 2:
        return 0.0
    n_eff = n_reference * n_current / (n_reference + n_current)
    return float(chi2.ppf(quantile, n_bins - 1) / n_eff)


def psi_categorical(reference: pd.Series, current: pd.Series) -> float:
    """PSI d'une variable catégorielle (classes = modalités)."""
    levels = sorted(set(reference.astype(str)) | set(current.astype(str)))
    ref_pct = reference.astype(str).value_counts(normalize=True).reindex(levels, fill_value=0).clip(lower=EPS)
    cur_pct = current.astype(str).value_counts(normalize=True).reindex(levels, fill_value=0).clip(lower=EPS)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def status(value: float, noise: float = 0.0) -> str:
    """Statut d'une variable : seuils métier classiques ET au-delà du bruit d'échantillonnage."""
    if value <= noise:
        return "stable"
    if value >= config.PSI_THRESHOLD_ALERT:
        return "alert"
    if value >= config.PSI_THRESHOLD_WARNING:
        return "warning"
    return "stable"


def psi_table(reference: pd.DataFrame, current: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    """PSI de chaque colonne commune (numérique ou catégorielle), trié par PSI décroissant."""
    rows = []
    for col in reference.columns.intersection(current.columns):
        if pd.api.types.is_numeric_dtype(reference[col]):
            value, n_bins = psi(reference[col].values, current[col].values, bins, return_bins=True)
        else:
            value = psi_categorical(reference[col], current[col])
            n_bins = reference[col].nunique()
        noise = noise_threshold(len(reference), len(current), n_bins)
        rows.append({"feature": col, "psi": value, "noise_threshold": noise, "status": status(value, noise)})
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def importance_shift(reference_shap: pd.DataFrame, current_shap: pd.DataFrame, top_k: int = 5) -> dict[str, Any]:
    """Compare l'explication globale (mean |SHAP|) entre référence et production."""
    cols = list(reference_shap.columns)
    ref_imp = reference_shap[cols].abs().mean()
    cur_imp = current_shap[cols].abs().mean()
    rho = spearmanr(ref_imp.values, cur_imp.values).statistic
    ref_top = list(ref_imp.sort_values(ascending=False).index[:top_k])
    cur_top = list(cur_imp.sort_values(ascending=False).index[:top_k])
    return {
        "spearman_rank_correlation": float(rho),
        "top_k": top_k,
        "reference_top_features": ref_top,
        "current_top_features": cur_top,
        "top_k_overlap": len(set(ref_top) & set(cur_top)) / top_k,
        "mean_abs_shap": {
            f: {
                "reference": float(ref_imp[f]),
                "current": float(cur_imp[f]),
                "relative_change": float((cur_imp[f] - ref_imp[f]) / (ref_imp[f] + 1e-12)),
            }
            for f in cols
        },
    }


def explanation_drift_report(reference_shap: pd.DataFrame, current_shap: pd.DataFrame) -> dict[str, Any]:
    """Rapport synthétique de dérive des explications (utilisé par l'API et le CLI)."""
    table = psi_table(reference_shap, current_shap)
    shift = importance_shift(reference_shap, current_shap)
    n_alert = int((table["status"] == "alert").sum())
    n_warn = int((table["status"] == "warning").sum())
    overall = "alert" if n_alert or shift["top_k_overlap"] < 0.6 else ("warning" if n_warn else "stable")
    return {
        "n_reference": len(reference_shap),
        "n_current": len(current_shap),
        "overall_status": overall,
        "n_features_alert": n_alert,
        "n_features_warning": n_warn,
        "max_psi": float(table["psi"].max()),
        "shap_psi": table.to_dict("records"),
        "importance_shift": shift,
        "thresholds": {"warning": config.PSI_THRESHOLD_WARNING, "alert": config.PSI_THRESHOLD_ALERT},
    }


# ------------------------------------------------------------------ chargement
def load_reference(reference_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """SHAP + variables du jeu de test, consignés par train.py comme référence."""
    reference_dir = Path(reference_dir or config.ARTIFACTS_DIR / "reference")
    return (
        pd.read_parquet(reference_dir / "reference_shap_values.parquet"),
        pd.read_parquet(reference_dir / "reference_features.parquet"),
    )


def load_prediction_log(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Lit le journal JSONL de l'API → (valeurs SHAP, variables d'entrée)."""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(), pd.DataFrame()
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records:
        return pd.DataFrame(), pd.DataFrame()
    shap_df = pd.DataFrame([r["shap_values"] for r in records])
    feat_df = pd.DataFrame([r["features"] for r in records])
    return shap_df, feat_df


def main() -> None:
    parser = argparse.ArgumentParser(description="PSI des valeurs SHAP (production vs référence)")
    parser.add_argument("--current", type=Path, default=config.PREDICTION_LOG_PATH, help="journal JSONL de l'API")
    parser.add_argument("--output", type=Path, help="fichier JSON de sortie")
    args = parser.parse_args()
    ref_shap, _ = load_reference()
    cur_shap, _ = load_prediction_log(args.current)
    if cur_shap.empty:
        raise SystemExit(f"Aucune prédiction dans {args.current}")
    report = explanation_drift_report(ref_shap, cur_shap)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    print(pd.DataFrame(report["shap_psi"]).to_string(index=False))
    print(
        f"\nStatut global : {report['overall_status']} | corrélation de rang des importances : "
        f"{report['importance_shift']['spearman_rank_correlation']:.3f}"
    )


if __name__ == "__main__":
    main()
