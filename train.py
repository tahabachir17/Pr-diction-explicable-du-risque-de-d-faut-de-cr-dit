"""Entraînement + SHAP + enregistrement MLflow (tracking & registry).

Usage :
    python train.py                     # entraîne, logge, enregistre et promeut "champion"
    python train.py --no-register       # sans Model Registry
    python train.py --skip-native-shap  # saute mlflow.shap.log_explanation (plus rapide)

Chaque version de modèle consigne automatiquement :
- les métriques de performance + le seuil de décision optimisé (coût 5:1) ;
- l'importance SHAP globale (métriques `shap_importance.<feature>` + CSV) ;
- les figures SHAP (beeswarm, barres, dépendances, waterfall) ;
- l'explication native MLflow (`mlflow.shap.log_explanation`) ;
- le modèle pyfunc qui embarque pipeline + TreeExplainer + référence SHAP.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from credit_xai import config, plots
from credit_xai.data import load_data, split_data
from credit_xai.model import DEFAULT_PARAMS, CreditRiskModel, build_pipeline
from credit_xai.pyfunc import CreditRiskPyfunc


def choose_threshold(y_true, proba) -> tuple[float, float]:
    """Seuil minimisant le coût métier moyen (FN coûte 5x plus que FP)."""
    grid = np.linspace(0.05, 0.95, 91)
    costs = []
    y = np.asarray(y_true)
    for t in grid:
        pred = proba >= t
        fn = np.sum((pred == 0) & (y == 1))
        fp = np.sum((pred == 1) & (y == 0))
        costs.append((config.COST_FN * fn + config.COST_FP * fp) / len(y))
    best = int(np.argmin(costs))
    return float(grid[best]), float(costs[best])


def evaluate(y_true, proba, threshold) -> dict:
    pred = (proba >= threshold).astype(int)
    y = np.asarray(y_true)
    fn = int(np.sum((pred == 0) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    return {
        "roc_auc": roc_auc_score(y, proba),
        "pr_auc": average_precision_score(y, proba),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "business_cost_per_applicant": (config.COST_FN * fn + config.COST_FP * fp) / len(y),
    }


def additivity_error(model: CreditRiskModel, X: pd.DataFrame, shap_df: pd.DataFrame) -> float:
    """|base + Σ SHAP − logit(p)| max : vérifie la propriété d'efficience de SHAP."""
    p = np.clip(model.predict_proba(X), 1e-9, 1 - 1e-9)
    logit = np.log(p / (1 - p))
    recon = model.expected_value + shap_df.sum(axis=1).values
    return float(np.max(np.abs(recon - logit)))


def build_reference(X: pd.DataFrame, shap_df: pd.DataFrame, proba) -> pd.DataFrame:
    ref = X.reset_index(drop=True).copy()
    for c in shap_df.columns:
        ref[config.SHAP_PREFIX + c] = shap_df[c].values
    ref[config.PROBA_COL] = np.asarray(proba)
    return ref


def train(params: dict | None = None):
    """Entraîne et renvoie tout ce qu'il faut pour logger (utilisable sans MLflow)."""
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)

    # 1) Seuil de décision choisi sur prédictions out-of-fold (pas de fuite du test)
    cv = StratifiedKFold(5, shuffle=True, random_state=config.RANDOM_STATE)
    oof = cross_val_predict(build_pipeline(params), X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    threshold, oof_cost = choose_threshold(y_train, oof)

    # 2) Modèle final
    pipeline = build_pipeline(params).fit(X_train, y_train)
    model = CreditRiskModel(pipeline=pipeline, threshold=threshold)

    proba_test = model.predict_proba(X_test)
    metrics = evaluate(y_test, proba_test, threshold)
    metrics["cv_oof_roc_auc"] = roc_auc_score(y_train, oof)
    metrics["cv_oof_business_cost"] = oof_cost

    # 3) SHAP sur le jeu de test (explication globale + référence de monitoring)
    shap_test = model.shap_values(X_test)
    metrics["shap_additivity_max_error"] = additivity_error(model, X_test, shap_test)
    importance = model.global_importance(X_test)

    return {
        "model": model, "X_train": X_train, "X_test": X_test, "y_test": y_test,
        "proba_test": proba_test, "shap_test": shap_test, "importance": importance,
        "metrics": metrics, "threshold": threshold,
    }


def save_local_artifacts(res: dict, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    model: CreditRiskModel = res["model"]
    paths = {
        "pipeline": out_dir / "pipeline.joblib",
        "explainer": out_dir / "explainer.joblib",
        "metadata": out_dir / "metadata.json",
        "reference": out_dir / "reference_shap.parquet",
    }
    joblib.dump(model.pipeline, paths["pipeline"])
    joblib.dump(model.explainer, paths["explainer"])
    metadata = {
        "threshold": res["threshold"],
        "base_value": model.expected_value,
        "features": config.FEATURES,
        "excluded_sensitive_features": config.SENSITIVE_FEATURES,
        "global_importance": res["importance"].round(6).to_dict(),
        "metrics": {k: round(float(v), 6) for k, v in res["metrics"].items()},
    }
    paths["metadata"].write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    build_reference(res["X_test"], res["shap_test"], res["proba_test"]).to_parquet(paths["reference"])
    return paths


def make_figures(res: dict, fig_dir: Path) -> list[Path]:
    model: CreditRiskModel = res["model"]
    X_test, shap_test, importance = res["X_test"], res["shap_test"], res["importance"]
    X_enc = model.transform(X_test)
    figs = [
        plots.summary_beeswarm(shap_test, X_enc, fig_dir / "shap_summary_beeswarm.png"),
        plots.importance_bar(importance, fig_dir / "shap_importance_bar.png"),
    ]
    for f in importance.index[:3]:
        figs.append(plots.dependence(f, shap_test, X_enc, fig_dir / f"shap_dependence_{f}.png"))
    # explication locale : demandeur au risque le plus élevé du jeu de test
    i = int(np.argmax(res["proba_test"]))
    figs.append(plots.waterfall(shap_test.iloc[i], X_test.iloc[i], model.expected_value,
                                fig_dir / "shap_waterfall_example.png"))
    return figs


def log_native_shap(model: CreditRiskModel, X_test: pd.DataFrame, n: int = 40) -> None:
    """Logging SHAP natif MLflow en une ligne (KernelExplainer, sur un échantillon)."""
    X_enc = model.transform(X_test).iloc[:n]
    clf = model.pipeline.named_steps["clf"]

    def predict_fn(arr):
        return clf.predict_proba(pd.DataFrame(arr, columns=config.FEATURES))[:, 1]

    mlflow.shap.log_explanation(predict_fn, X_enc)


def log_pyfunc(paths: dict[str, Path], X_test: pd.DataFrame, res: dict):
    example = X_test.iloc[:3]
    sig_out = CreditRiskPyfunc()
    sig_out.model, sig_out.metadata = res["model"], {}
    output = sig_out.predict(None, example)
    signature = infer_signature(example, output)
    kwargs = dict(
        python_model=CreditRiskPyfunc(),
        artifacts={k: str(v) for k, v in paths.items()},
        code_paths=[str(config.ROOT / "credit_xai")],
        signature=signature,
        input_example=example,
        pip_requirements=str(config.ROOT / "requirements.txt"),
    )
    try:
        return mlflow.pyfunc.log_model(name="model", **kwargs)  # MLflow >= 3
    except TypeError:
        return mlflow.pyfunc.log_model(artifact_path="model", **kwargs)


def save_local_pyfunc(paths: dict[str, Path]) -> None:
    if config.LOCAL_MODEL_DIR.exists():
        shutil.rmtree(config.LOCAL_MODEL_DIR)
    mlflow.pyfunc.save_model(
        path=str(config.LOCAL_MODEL_DIR),
        python_model=CreditRiskPyfunc(),
        artifacts={k: str(v) for k, v in paths.items()},
        code_paths=[str(config.ROOT / "credit_xai")],
        pip_requirements=str(config.ROOT / "requirements.txt"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-register", action="store_true", help="ne pas utiliser le Model Registry")
    parser.add_argument("--skip-native-shap", action="store_true")
    parser.add_argument("--n-estimators", type=int, default=DEFAULT_PARAMS["n_estimators"])
    parser.add_argument("--max-depth", type=int, default=DEFAULT_PARAMS["max_depth"])
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_PARAMS["learning_rate"])
    args = parser.parse_args()

    params = {"n_estimators": args.n_estimators, "max_depth": args.max_depth,
              "learning_rate": args.learning_rate}

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.EXPERIMENT_NAME)

    res = train(params)
    m = res["metrics"]
    print(f"ROC AUC test = {m['roc_auc']:.3f} | seuil = {res['threshold']:.2f} | "
          f"coût/demandeur = {m['business_cost_per_applicant']:.3f} | "
          f"erreur additivité SHAP = {m['shap_additivity_max_error']:.2e}")
    print("Top-5 SHAP :", ", ".join(res["importance"].index[:5]))

    with mlflow.start_run(run_name="xgboost-shap") as run:
        mlflow.log_params({**DEFAULT_PARAMS, **params, "threshold": round(res["threshold"], 4),
                           "encoding": "ordinal", "explainer": "shap.TreeExplainer",
                           "excluded_features": ",".join(config.SENSITIVE_FEATURES),
                           "n_train": len(res["X_train"]), "n_test": len(res["X_test"])})
        mlflow.log_metrics(m)
        mlflow.log_metrics({f"shap_importance.{k}": float(v) for k, v in res["importance"].items()})
        mlflow.set_tags({"model_family": "xgboost", "xai": "shap",
                         "top3_features": ",".join(res["importance"].index[:3])})

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            paths = save_local_artifacts(res, tmp / "model_artifacts")
            fig_dir = tmp / "figures"
            make_figures(res, fig_dir)
            res["importance"].rename("mean_abs_shap").to_csv(tmp / "global_importance.csv")
            mlflow.log_artifacts(str(fig_dir), "explanations/figures")
            mlflow.log_artifact(str(tmp / "global_importance.csv"), "explanations")
            mlflow.log_artifact(str(paths["reference"]), "explanations")

            if not args.skip_native_shap:
                try:
                    log_native_shap(res["model"], res["X_test"])
                except Exception as exc:  # noqa: BLE001
                    print(f"[warn] mlflow.shap.log_explanation a échoué : {exc}")

            model_info = log_pyfunc(paths, res["X_test"], res)

            # copies locales (servies par l'API si le registry est indisponible / Docker)
            local = save_local_artifacts(res, config.ARTIFACTS_DIR / "model_artifacts")
            save_local_pyfunc(local)
            shutil.copytree(fig_dir, config.REPORTS_DIR / "figures", dirs_exist_ok=True)

        if not args.no_register:
            mv = mlflow.register_model(model_info.model_uri, config.REGISTERED_MODEL_NAME)
            client = MlflowClient()
            client.set_registered_model_alias(config.REGISTERED_MODEL_NAME, config.CHAMPION_ALIAS, mv.version)
            client.set_model_version_tag(config.REGISTERED_MODEL_NAME, mv.version, "top3_shap",
                                         ",".join(res["importance"].index[:3]))
            client.set_model_version_tag(config.REGISTERED_MODEL_NAME, mv.version, "roc_auc",
                                         f"{m['roc_auc']:.4f}")
            print(f"Modèle enregistré : {config.REGISTERED_MODEL_NAME} v{mv.version} "
                  f"(alias @{config.CHAMPION_ALIAS})")

        print(f"Run MLflow : {run.info.run_id}")


if __name__ == "__main__":
    main()
