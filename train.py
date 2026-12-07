"""Entraînement XGBoost + explications SHAP + enregistrement MLflow (Tracking & Registry).

Étapes :
 1. chargement / découpage stratifié du German Credit Dataset ;
 2. validation croisée 5 plis et choix du seuil minimisant le coût métier (FN = 5, FP = 1) ;
 3. entraînement final et évaluation sur le jeu de test ;
 4. explications SHAP (TreeExplainer) : globale (summary/bar), locale (waterfall), dépendances ;
 5. MLflow : paramètres, métriques, dataset, artefacts SHAP, explication `mlflow.shap`,
    modèle pyfunc « modèle + explainer », enregistrement au Registry, tags SHAP sur la
    version et alias `champion` si le quality gate est franchi ;
 6. export local (artifacts/) utilisé par l'API et par le monitoring.

Usage : python train.py [--n-estimators 300 --max-depth 3 --learning-rate 0.05] [--no-register]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import joblib  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from mlflow.models import infer_signature  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold  # noqa: E402

from credit_xai import config  # noqa: E402
from credit_xai.data import category_levels, load_dataset, split_dataset  # noqa: E402
from credit_xai.explain import (  # noqa: E402
    ExplainableCreditModel,
    additivity_error,
    global_importance,
    template_narrative,
)
from credit_xai.model import CreditRiskPyfunc, build_pipeline  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

PIP_REQUIREMENTS = [
    f"mlflow=={mlflow.__version__}",
    f"shap=={shap.__version__}",
    f"xgboost=={__import__('xgboost').__version__}",
    f"scikit-learn=={__import__('sklearn').__version__}",
    f"pandas=={pd.__version__}",
    f"numpy=={np.__version__}",
    f"joblib=={joblib.__version__}",
]


# ----------------------------------------------------------------- métriques
def business_cost(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Coût moyen par dossier avec la matrice de coût du German Credit (FN = 5, FP = 1)."""
    fn = np.sum((y_true == 1) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    return float((config.COST_FALSE_NEGATIVE * fn + config.COST_FALSE_POSITIVE * fp) / len(y_true))


def optimal_threshold(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Seuil de décision minimisant le coût métier (calculé sur des prédictions out-of-fold)."""
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    costs = [business_cost(y_true, (proba >= t).astype(int)) for t in grid]
    return float(grid[int(np.argmin(costs))])


def evaluate(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> dict[str, float]:
    y_pred = (proba >= threshold).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, proba),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "brier": brier_score_loss(y_true, proba),
        "business_cost": business_cost(y_true, y_pred),
    }


def cross_validate(params: dict, X: pd.DataFrame, y: pd.Series, n_splits: int = 5):
    """Prédictions out-of-fold et AUC par pli."""
    oof = np.zeros(len(X))
    aucs = []
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=config.RANDOM_STATE)
    for train_idx, val_idx in folds.split(X, y):
        pipe = clone(build_pipeline(params))
        pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
        oof[val_idx] = pipe.predict_proba(X.iloc[val_idx])[:, 1]
        aucs.append(roc_auc_score(y.iloc[val_idx], oof[val_idx]))
    return oof, np.array(aucs)


# ------------------------------------------------------------------- figures
def make_shap_figures(
    model: ExplainableCreditModel, X_test: pd.DataFrame, y_test: pd.Series, shap_values: np.ndarray, out: Path
) -> dict[str, Any]:
    """Explication globale (beeswarm + bar), locale (waterfall) et dépendances top-3."""
    out.mkdir(parents=True, exist_ok=True)
    X_enc = model.transform(X_test)
    names = model.feature_names
    explanation = shap.Explanation(
        values=shap_values, base_values=np.full(len(X_enc), model.base_value), data=X_enc.values, feature_names=names
    )

    plt.figure()
    shap.plots.beeswarm(explanation, max_display=15, show=False)
    plt.title("SHAP – explication globale (jeu de test, log-odds de défaut)")
    plt.tight_layout()
    plt.savefig(out / "shap_summary_beeswarm.png", dpi=130, bbox_inches="tight")
    plt.close("all")

    plt.figure()
    shap.plots.bar(explanation, max_display=15, show=False)
    plt.title("Importance globale : moyenne des |SHAP|")
    plt.tight_layout()
    plt.savefig(out / "shap_importance_bar.png", dpi=130, bbox_inches="tight")
    plt.close("all")

    # Exemple local : le vrai défaut le plus risqué du jeu de test + un bon payeur sûr.
    proba = model.predict_proba(X_test)
    defaults = np.where(y_test.values == 1)[0]
    idx_risky = int(defaults[np.argmax(proba[defaults])])
    goods = np.where(y_test.values == 0)[0]
    idx_safe = int(goods[np.argmin(proba[goods])])
    raw_values = X_test[names].values  # valeurs d'origine (modalités lisibles)
    for tag, idx in (("risky", idx_risky), ("safe", idx_safe)):
        local = shap.Explanation(
            values=shap_values[idx], base_values=model.base_value, data=raw_values[idx], feature_names=names
        )
        plt.figure()
        shap.plots.waterfall(local, max_display=10, show=False)
        plt.title(f"Explication locale – client test #{X_test.index[idx]} – P(défaut) = {proba[idx]:.1%}")
        plt.tight_layout()
        plt.savefig(out / f"shap_waterfall_{tag}.png", dpi=130, bbox_inches="tight")
        plt.close("all")

    importance = global_importance(shap_values, names)
    for feature in importance["feature"].head(3):
        plt.figure()
        shap.plots.scatter(explanation[:, feature], show=False)
        plt.title(f"Dépendance SHAP : {feature}")
        plt.tight_layout()
        plt.savefig(out / f"shap_dependence_{feature}.png", dpi=110, bbox_inches="tight")
        plt.close("all")

    return {"local_examples": {"risky": X_test.index[idx_risky], "safe": X_test.index[idx_safe]}}


# ------------------------------------------------------------- entraînement
def run_training(
    params: dict[str, Any] | None = None,
    tracking_uri: str | None = None,
    artifacts_dir: Path | None = None,
    register: bool = True,
    log_kernel_explanation: bool = True,
    figures_dir: Path | None = None,
) -> dict[str, Any]:
    params = {**config.DEFAULT_PARAMS, **(params or {})}
    artifacts_dir = Path(artifacts_dir or config.ARTIFACTS_DIR)
    mlflow.set_tracking_uri(tracking_uri or config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.EXPERIMENT_NAME)

    X, y = load_dataset()
    X_train, X_test, y_train, y_test = split_dataset(X, y)

    oof, cv_aucs = cross_validate(params, X_train, y_train)
    threshold = optimal_threshold(y_train.values, oof)

    pipeline = build_pipeline(params).fit(X_train, y_train)
    model = ExplainableCreditModel(pipeline, threshold)
    proba_test = model.predict_proba(X_test)
    metrics = {f"test_{k}": float(v) for k, v in evaluate(y_test.values, proba_test, threshold).items()}
    metrics.update({"cv_auc_mean": float(cv_aucs.mean()), "cv_auc_std": float(cv_aucs.std())})

    # --- SHAP ---------------------------------------------------------------
    shap_test = model.shap_values(X_test)
    metrics["shap_additivity_max_error"] = additivity_error(model, X_test)
    importance = global_importance(shap_test, model.feature_names)
    top_features = importance["feature"].head(5).tolist()

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        shap_dir = tmp / "shap"
        examples = make_shap_figures(model, X_test, y_test, shap_test, shap_dir)
        importance.to_csv(shap_dir / "global_importance.csv", index=False)
        shap_df = pd.DataFrame(shap_test, columns=model.feature_names, index=X_test.index)
        shap_df.to_parquet(shap_dir / "reference_shap_values.parquet")
        X_test.to_parquet(shap_dir / "reference_features.parquet")

        sample_expl = model.explain(X_test.loc[list(examples["local_examples"].values())])
        for res in sample_expl:
            res["narrative"] = template_narrative(res)
        with open(shap_dir / "local_explanations_examples.json", "w", encoding="utf-8") as fh:
            json.dump(sample_expl, fh, ensure_ascii=False, indent=2)

        metadata = {
            "model_name": config.REGISTERED_MODEL_NAME,
            "trained_at": datetime.now().isoformat(timespec="seconds"),
            "threshold": threshold,
            "base_value": model.base_value,
            "feature_names": model.feature_names,
            "categories": category_levels(X),
            "metrics": metrics,
            "params": {k: v for k, v in params.items()},
            "global_importance": importance[["feature", "mean_abs_shap", "mean_shap", "rank"]].to_dict("records"),
        }
        model_files = tmp / "model_files"
        model_files.mkdir()
        joblib.dump(pipeline, model_files / "pipeline.joblib")
        joblib.dump(model.explainer, model_files / "explainer.joblib")
        with open(model_files / "metadata.json", "w", encoding="utf-8") as fh:
            json.dump(metadata, fh, ensure_ascii=False, indent=2, default=float)
        pyfunc_artifacts = {
            "pipeline": str(model_files / "pipeline.joblib"),
            "explainer": str(model_files / "explainer.joblib"),
            "metadata": str(model_files / "metadata.json"),
        }

        # --- MLflow -----------------------------------------------------------
        run_name = f"xgb-shap-{datetime.now():%Y%m%d-%H%M%S}"
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.set_tags(
                {
                    "model_family": "xgboost",
                    "explainer": "shap.TreeExplainer",
                    "shap_output_space": "log-odds",
                    "dataset": "German Credit (UCI / OpenML credit-g)",
                    "shap.top_features": ",".join(top_features),
                }
            )
            mlflow.log_params(
                {**params, "decision_threshold": threshold, "n_train": len(X_train), "n_test": len(X_test)}
            )
            train_df = X_train.assign(default=y_train.values)
            mlflow.log_input(
                mlflow.data.from_pandas(
                    train_df, source=str(config.DATA_PATH), name="german_credit_train", targets="default"
                ),
                context="training",
            )
            mlflow.log_metrics(metrics)
            # Importance SHAP de chaque variable en métrique => comparable entre runs dans l'UI.
            mlflow.log_metrics({f"shap_mean_abs.{r.feature}": float(r.mean_abs_shap) for r in importance.itertuples()})
            mlflow.log_artifacts(str(shap_dir), artifact_path="shap")

            if log_kernel_explanation:
                # Explication « en une ligne » via mlflow.shap (KernelExplainer, espace probabilité) :
                # contrôle croisé, indépendant du modèle, de l'explication TreeExplainer.
                X_enc = model.transform(X_test.iloc[:25])
                cols = list(X_enc.columns)
                clf = pipeline.named_steps["model"]
                mlflow.shap.log_explanation(lambda arr: clf.predict_proba(pd.DataFrame(arr, columns=cols))[:, 1], X_enc)

            input_example = X_test.head(3)
            signature = infer_signature(input_example, _pyfunc_output(model, input_example))
            model_info = mlflow.pyfunc.log_model(
                name="model",
                python_model=CreditRiskPyfunc(),
                artifacts=pyfunc_artifacts,
                code_paths=[str(config.ROOT / "credit_xai")],
                signature=signature,
                input_example=input_example,
                pip_requirements=PIP_REQUIREMENTS,
                registered_model_name=config.REGISTERED_MODEL_NAME if register else None,
            )

            version = None
            if register:
                version = _annotate_model_version(model_info, metrics, importance, threshold, run.info.run_id)

        # --- Export local (API / Docker / monitoring) ---------------------------
        local_model_dir = artifacts_dir / "model"
        if local_model_dir.exists():
            shutil.rmtree(local_model_dir)
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        mlflow.pyfunc.save_model(
            path=str(local_model_dir),
            python_model=CreditRiskPyfunc(),
            artifacts=pyfunc_artifacts,
            code_paths=[str(config.ROOT / "credit_xai")],
            signature=signature,
            input_example=input_example,
            pip_requirements=PIP_REQUIREMENTS,
        )
        reference_dir = artifacts_dir / "reference"
        reference_dir.mkdir(exist_ok=True)
        for name in ("reference_shap_values.parquet", "reference_features.parquet", "global_importance.csv"):
            shutil.copy(shap_dir / name, reference_dir / name)
        if figures_dir is not None:
            figures_dir.mkdir(parents=True, exist_ok=True)
            for png in shap_dir.glob("*.png"):
                shutil.copy(png, figures_dir / png.name)
            shutil.copy(
                shap_dir / "local_explanations_examples.json", figures_dir.parent / "local_explanations_examples.json"
            )

    summary = {
        "run_id": run.info.run_id,
        "model_uri": model_info.model_uri,
        "registered_version": version,
        "threshold": threshold,
        "metrics": metrics,
        "top_features": top_features,
        "local_model_path": str(local_model_dir),
    }
    with open(artifacts_dir / "training_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2, default=str)
    return summary


def _pyfunc_output(model: ExplainableCreditModel, X: pd.DataFrame) -> pd.DataFrame:
    """Sortie de référence du pyfunc, pour inférer la signature MLflow."""
    wrapper = CreditRiskPyfunc()
    wrapper.model = model
    return wrapper.predict(None, X)


def _annotate_model_version(model_info, metrics, importance: pd.DataFrame, threshold: float, run_id: str) -> str:
    """Consigne l'explication globale sur la version du Registry et gère l'alias champion."""
    client = MlflowClient()
    version = str(model_info.registered_model_version)
    name = config.REGISTERED_MODEL_NAME
    top = importance.head(5)
    table = "\n".join(f"| {r.rank} | `{r.feature}` | {r.label} | {r.mean_abs_shap:.4f} |" for r in top.itertuples())
    description = (
        f"XGBoost + SHAP TreeExplainer (run `{run_id}`).\n\n"
        f"AUC test = {metrics['test_roc_auc']:.3f}, seuil métier = {threshold:.2f}.\n\n"
        "**Explication globale (top-5 mean |SHAP|, log-odds)**\n\n"
        "| Rang | Variable | Libellé | mean abs SHAP |\n|---|---|---|---|\n" + table
    )
    client.update_model_version(name, version, description=description)
    tags = {
        "shap.top_features": ",".join(top["feature"]),
        "shap.top1": top.iloc[0]["feature"],
        "shap.additivity_max_error": f"{metrics['shap_additivity_max_error']:.2e}",
        "test_roc_auc": f"{metrics['test_roc_auc']:.4f}",
        "decision_threshold": f"{threshold:.2f}",
    }
    passed = metrics["test_roc_auc"] >= config.MIN_TEST_AUC and metrics["shap_additivity_max_error"] < 1e-3
    tags["validation_status"] = "passed" if passed else "failed"
    for key, value in tags.items():
        client.set_model_version_tag(name, version, key, value)
    if passed:
        client.set_registered_model_alias(name, config.CHAMPION_ALIAS, version)
    return version


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-estimators", type=int, default=config.DEFAULT_PARAMS["n_estimators"])
    parser.add_argument("--max-depth", type=int, default=config.DEFAULT_PARAMS["max_depth"])
    parser.add_argument("--learning-rate", type=float, default=config.DEFAULT_PARAMS["learning_rate"])
    parser.add_argument("--no-register", action="store_true", help="ne pas enregistrer au Model Registry")
    parser.add_argument(
        "--skip-kernel-explanation", action="store_true", help="ne pas appeler mlflow.shap.log_explanation"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_training(
        params={"n_estimators": args.n_estimators, "max_depth": args.max_depth, "learning_rate": args.learning_rate},
        register=not args.no_register,
        log_kernel_explanation=not args.skip_kernel_explanation,
        figures_dir=config.FIGURES_DIR,
    )
    m = summary["metrics"]
    print("=" * 70)
    print(f"Run MLflow           : {summary['run_id']}")
    print(f"Version au Registry  : {config.REGISTERED_MODEL_NAME} v{summary['registered_version']}")
    print(f"AUC CV (5 plis)      : {m['cv_auc_mean']:.3f} ± {m['cv_auc_std']:.3f}")
    print(f"AUC test             : {m['test_roc_auc']:.3f} | F1 {m['test_f1']:.3f} | rappel {m['test_recall']:.3f}")
    print(f"Seuil métier         : {summary['threshold']:.2f} | coût moyen {m['test_business_cost']:.3f}")
    print(f"Additivité SHAP      : erreur max {m['shap_additivity_max_error']:.2e}")
    print(f"Top features SHAP    : {', '.join(summary['top_features'])}")
    print(f"Modèle local         : {summary['local_model_path']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
