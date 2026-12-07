"""Surveillance de la dérive des explications (PSI sur SHAP + rapport Evidently).

Usage :
    python -m monitoring.run_monitoring --current monitoring/data/production_drift.parquet
    python -m monitoring.run_monitoring --current logs/predictions.jsonl   # journal de l'API

Produit dans reports/monitoring/<nom>/ :
    psi_report.json, psi_report.md, psi_shap.png, psi_features.png,
    evidently_shap_drift.html (si Evidently est installé)
et logge le tout dans un run MLflow « monitoring » (option --log-mlflow).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from credit_xai import config, plots
from monitoring.psi import drift_summary

DEFAULT_REFERENCE = config.ARTIFACTS_DIR / "model_artifacts" / "reference_shap.parquet"


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    if path.suffix == ".csv":
        return pd.read_csv(path)
    return pd.read_parquet(path)


def evidently_report(ref: pd.DataFrame, cur: pd.DataFrame, path: Path) -> bool:
    """Rapport Evidently DataDrift appliqué aux valeurs SHAP (compatible 0.4.x et >= 0.7)."""
    try:
        try:  # API récente (evidently >= 0.7)
            from evidently import Report
            from evidently.presets import DataDriftPreset

            snapshot = Report([DataDriftPreset()]).run(current_data=cur, reference_data=ref)
            snapshot.save_html(str(path))
        except ImportError:  # API historique (evidently 0.4.x)
            from evidently.metric_preset import DataDriftPreset
            from evidently.report import Report

            report = Report(metrics=[DataDriftPreset()])
            report.run(reference_data=ref, current_data=cur)
            report.save_html(str(path))
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] rapport Evidently non généré : {exc}")
        return False


def to_markdown(summary: dict, name: str) -> str:
    lines = [f"# Rapport de dérive des explications – {name}", "",
             f"- Référence : {summary['n_reference']} lignes — Courant : {summary['n_current']} lignes",
             f"- **Statut global : {summary['overall_status'].upper()}**",
             f"- PSI SHAP max : {summary['max_shap_psi']:.3f}"]
    if "score_psi" in summary:
        lines.append(f"- PSI du score (probabilité) : {summary['score_psi']['psi']:.3f} "
                     f"({summary['score_psi']['status']})")
    sh = summary["importance_shift"]
    lines += [f"- Corrélation de Spearman des rangs d'importance : {sh['spearman_rank_correlation']:.3f}",
              f"- Top-5 référence : {', '.join(sh['reference_top5'])}",
              f"- Top-5 courant : {', '.join(sh['current_top5'])}", "",
              "## PSI des valeurs SHAP", "", "| Variable | PSI | Statut |", "|---|---:|---|"]
    lines += [f"| {r['feature']} | {r['psi']:.3f} | {r['status']} |" for r in summary["shap_psi"]]
    if "feature_psi" in summary:
        lines += ["", "## PSI des variables numériques", "", "| Variable | PSI | Statut |", "|---|---:|---|"]
        lines += [f"| {r['feature']} | {r['psi']:.3f} | {r['status']} |" for r in summary["feature_psi"]]
    return "\n".join(lines) + "\n"


def run(current: Path, reference: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_X, ref_shap, ref_p = config.split_reference(read_table(reference))
    cur_X, cur_shap, cur_p = config.split_reference(read_table(current))

    summary = drift_summary(ref_shap, cur_shap, ref_X, cur_X, ref_p, cur_p)
    (out_dir / "psi_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "psi_report.md").write_text(to_markdown(summary, out_dir.name), encoding="utf-8")

    shap_psi = pd.Series({r["feature"]: r["psi"] for r in summary["shap_psi"]})
    plots.psi_bar(shap_psi, config.PSI_WARNING, config.PSI_ALERT,
                  f"PSI des valeurs SHAP – {out_dir.name}", out_dir / "psi_shap.png")
    feat_psi = pd.Series({r["feature"]: r["psi"] for r in summary.get("feature_psi", [])})
    if len(feat_psi):
        plots.psi_bar(feat_psi, config.PSI_WARNING, config.PSI_ALERT,
                      f"PSI des variables numériques – {out_dir.name}", out_dir / "psi_features.png")
    evidently_report(ref_shap, cur_shap, out_dir / "evidently_shap_drift.html")
    return summary


def log_to_mlflow(summary: dict, out_dir: Path, name: str) -> None:
    import mlflow

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.EXPERIMENT_NAME + "-monitoring")
    with mlflow.start_run(run_name=f"explanation-drift-{name}"):
        mlflow.log_metric("max_shap_psi", summary["max_shap_psi"])
        mlflow.log_metric("n_features_shap_drift", summary["n_features_shap_drift"])
        mlflow.log_metric("importance_rank_spearman",
                          summary["importance_shift"]["spearman_rank_correlation"])
        for r in summary["shap_psi"]:
            mlflow.log_metric(f"shap_psi.{r['feature']}", r["psi"])
        mlflow.set_tag("overall_status", summary["overall_status"])
        mlflow.log_artifacts(str(out_dir), "monitoring")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--name", default=None, help="nom du rapport (défaut : nom du fichier)")
    parser.add_argument("--log-mlflow", action="store_true")
    parser.add_argument("--fail-on-drift", action="store_true", help="code retour 1 si dérive")
    args = parser.parse_args()

    name = args.name or args.current.stem
    out_dir = config.REPORTS_DIR / "monitoring" / name
    summary = run(args.current, args.reference, out_dir)
    print(to_markdown(summary, name))
    print(f"Rapports écrits dans {out_dir}")
    if args.log_mlflow:
        log_to_mlflow(summary, out_dir, name)
    if args.fail_on_drift and summary["overall_status"] == "drift":
        sys.exit(1)


if __name__ == "__main__":
    main()
