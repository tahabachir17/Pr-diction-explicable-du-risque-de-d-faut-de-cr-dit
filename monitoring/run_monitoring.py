"""Exécute le monitoring de dérive des explications et consigne les résultats dans MLflow.

Pour chaque scénario journalisé par l'API (monitoring/logs/<scénario>.jsonl) :
  1. PSI des valeurs SHAP (dérive des explications) et PSI des variables d'entrée ;
  2. décalage de l'explication globale (rang des importances, recouvrement du top-5) ;
  3. rapports Evidently HTML (SHAP + données) ;
  4. figures + rapport Markdown/JSON dans monitoring/reports/ ;
  5. run MLflow dans l'expérience « credit-default-xai-monitoring ».

Usage : python -m monitoring.run_monitoring [--scenarios stable drifted] [--no-mlflow] [--fail-on-alert]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from credit_xai import config  # noqa: E402
from monitoring.evidently_report import build_reports  # noqa: E402
from monitoring.psi import explanation_drift_report, load_prediction_log, load_reference, psi_table  # noqa: E402

LOG_DIR = config.ROOT / "monitoring" / "logs"
REPORT_DIR = config.ROOT / "monitoring" / "reports"
STATUS_COLORS = {"stable": "#2e7d32", "warning": "#f9a825", "alert": "#c62828"}


def analyse(name: str, ref_shap: pd.DataFrame, ref_feat: pd.DataFrame, log_path: Path) -> dict[str, Any]:
    cur_shap, cur_feat = load_prediction_log(log_path)
    if cur_shap.empty:
        raise FileNotFoundError(f"Journal vide ou absent : {log_path} (lancez monitoring.simulate_production)")
    report = explanation_drift_report(ref_shap, cur_shap)
    report["scenario"] = name
    report["feature_psi"] = psi_table(ref_feat, cur_feat).to_dict("records")
    report["evidently"] = build_reports(ref_shap, cur_shap, ref_feat, cur_feat, REPORT_DIR, name)
    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    report["mean_probability_default"] = float(np.mean([r["probability_default"] for r in records]))
    report["share_high_risk"] = float(np.mean([r["prediction"] for r in records]))
    return report


def plot_psi(reports: list[dict[str, Any]], path: Path) -> None:
    features = [r["feature"] for r in reports[-1]["shap_psi"]][::-1]
    fig, axes = plt.subplots(1, len(reports), figsize=(6 * len(reports), 7), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, rep in zip(axes, reports, strict=True):
        table = pd.DataFrame(rep["shap_psi"]).set_index("feature").loc[features]
        ax.barh(features, table["psi"], color=[STATUS_COLORS[s] for s in table["status"]])
        ax.axvline(config.PSI_THRESHOLD_WARNING, ls="--", c="#f9a825", lw=1, label="0.10 (surveillance)")
        ax.axvline(config.PSI_THRESHOLD_ALERT, ls="--", c="#c62828", lw=1, label="0.25 (alerte)")
        ax.set_title(f"PSI des valeurs SHAP – scénario « {rep['scenario']} »\nstatut : {rep['overall_status']}")
        ax.set_xlabel("PSI")
        ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_importance_shift(rep: dict[str, Any], path: Path) -> None:
    imp = pd.DataFrame(rep["importance_shift"]["mean_abs_shap"]).T.sort_values("reference")
    fig, ax = plt.subplots(figsize=(8, 7))
    y = np.arange(len(imp))
    ax.barh(y - 0.2, imp["reference"], height=0.4, label="référence (test)", color="#607d8b")
    ax.barh(y + 0.2, imp["current"], height=0.4, label=f"production ({rep['scenario']})", color="#d84315")
    ax.set_yticks(y, imp.index)
    ax.set_xlabel("mean |SHAP| (log-odds)")
    rho = rep["importance_shift"]["spearman_rank_correlation"]
    ax.set_title(f"Explication globale : référence vs production\nSpearman des rangs = {rho:.2f}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_markdown(reports: list[dict[str, Any]], path: Path) -> None:
    lines = [
        "# Rapport de monitoring – dérive des explications SHAP",
        "",
        "Référence : valeurs SHAP du jeu de test consignées à l'entraînement. "
        "Seuils PSI : < 0.10 stable, 0.10–0.25 surveillance, ≥ 0.25 alerte.",
        "",
        "| Scénario | n | Statut | PSI SHAP max | Variables en alerte | Spearman importances | Recouvrement top-5 "
        "| P(défaut) moyenne | Part haut risque | Evidently : colonnes SHAP en dérive |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in reports:
        ev = r["evidently"]["shap"]
        lines.append(
            f"| {r['scenario']} | {r['n_current']} | **{r['overall_status']}** | {r['max_psi']:.3f} | "
            f"{r['n_features_alert']} | {r['importance_shift']['spearman_rank_correlation']:.3f} | "
            f"{r['importance_shift']['top_k_overlap']:.0%} | {r['mean_probability_default']:.1%} | "
            f"{r['share_high_risk']:.1%} | {ev.get('n_drifted_columns')}/{ev.get('n_columns')} |"
        )
    for r in reports:
        lines += [
            "",
            f"## Scénario « {r['scenario']} »",
            "",
            "| Variable | PSI SHAP | Seuil de bruit (χ² 99 %) | Statut | PSI entrée |",
            "|---|---|---|---|---|",
        ]
        feat_psi = {d["feature"]: d["psi"] for d in r["feature_psi"]}
        for row in r["shap_psi"][:10]:
            lines.append(
                f"| `{row['feature']}` | {row['psi']:.3f} | {row['noise_threshold']:.3f} | {row['status']} "
                f"| {feat_psi.get(row['feature'], float('nan')):.3f} |"
            )
        shift = r["importance_shift"]
        lines += [
            "",
            f"Top-5 référence : {', '.join(shift['reference_top_features'])}  ",
            f"Top-5 production : {', '.join(shift['current_top_features'])}",
            "",
            f"Rapports Evidently : [`{r['evidently']['shap']['html']}`]({Path(r['evidently']['shap']['html']).name}), "
            f"[`{r['evidently']['data']['html']}`]({Path(r['evidently']['data']['html']).name})",
        ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def log_to_mlflow(rep: dict[str, Any], artifacts: list[Path]) -> str:
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.MONITORING_EXPERIMENT_NAME)
    with mlflow.start_run(run_name=f"explanation-drift-{rep['scenario']}") as run:
        mlflow.set_tags({"scenario": rep["scenario"], "overall_status": rep["overall_status"], "monitor": "shap_psi"})
        mlflow.log_metrics(
            {
                "max_shap_psi": rep["max_psi"],
                "n_features_alert": rep["n_features_alert"],
                "n_features_warning": rep["n_features_warning"],
                "importance_spearman": rep["importance_shift"]["spearman_rank_correlation"],
                "top5_overlap": rep["importance_shift"]["top_k_overlap"],
                "mean_probability_default": rep["mean_probability_default"],
                "share_high_risk": rep["share_high_risk"],
                **{f"shap_psi.{d['feature']}": d["psi"] for d in rep["shap_psi"]},
                **{f"feature_psi.{d['feature']}": d["psi"] for d in rep["feature_psi"]},
            }
        )
        mlflow.log_dict(rep, f"drift_{rep['scenario']}.json")
        for path in artifacts:
            mlflow.log_artifact(str(path))
        return run.info.run_id


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenarios", nargs="+", default=["stable", "drifted"])
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--fail-on-alert", action="store_true", help="code retour 1 si un scénario est en alerte")
    args = parser.parse_args()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ref_shap, ref_feat = load_reference()
    reports = [analyse(name, ref_shap, ref_feat, LOG_DIR / f"{name}.jsonl") for name in args.scenarios]

    psi_png = REPORT_DIR / "shap_psi_by_scenario.png"
    plot_psi(reports, psi_png)
    shift_pngs = []
    for rep in reports:
        png = REPORT_DIR / f"importance_shift_{rep['scenario']}.png"
        plot_importance_shift(rep, png)
        shift_pngs.append(png)
    with open(REPORT_DIR / "drift_summary.json", "w", encoding="utf-8") as fh:
        json.dump(reports, fh, indent=2, ensure_ascii=False)
    write_markdown(reports, REPORT_DIR / "drift_report.md")
    for png in [psi_png, *shift_pngs]:
        shutil.copy(png, config.FIGURES_DIR / png.name)

    for rep in reports:
        run_id = None
        if not args.no_mlflow:
            html = [config.ROOT / rep["evidently"]["shap"]["html"], config.ROOT / rep["evidently"]["data"]["html"]]
            run_id = log_to_mlflow(rep, [psi_png, REPORT_DIR / f"importance_shift_{rep['scenario']}.png", *html])
        top = ", ".join(f"{d['feature']}={d['psi']:.2f}" for d in rep["shap_psi"][:3])
        print(
            f"[{rep['scenario']:>8}] statut={rep['overall_status']:<7} PSI SHAP max={rep['max_psi']:.3f} "
            f"(top : {top}) | Spearman={rep['importance_shift']['spearman_rank_correlation']:.2f}"
            + (f" | run MLflow {run_id}" if run_id else "")
        )
    print(f"Rapports : {REPORT_DIR.relative_to(config.ROOT)}/drift_report.md")

    if args.fail_on_alert and any(r["overall_status"] == "alert" for r in reports):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
