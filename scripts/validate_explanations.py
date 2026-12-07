"""Quality gate des explications (exécuté en CI après `python train.py`).

Vérifie sur le modèle exporté (artifacts/model) :
  1. performance minimale (AUC test ≥ MIN_TEST_AUC) ;
  2. additivité SHAP sur tout le dataset (base + Σ SHAP = logit p) ;
  3. stabilité de l'explication globale : la variable dominante attendue est dans le top-3
     et le classement des importances est stable entre deux moitiés du dataset ;
  4. (option --check-monitoring) le détecteur de dérive classe bien les scénarios :
     « stable » ⇒ pas d'alerte, « drifted » ⇒ alerte.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from credit_xai import config  # noqa: E402
from credit_xai.data import load_dataset  # noqa: E402
from credit_xai.explain import additivity_error, global_importance  # noqa: E402
from credit_xai.model import load_explainable_model  # noqa: E402

EXPECTED_TOP_FEATURE = "checking_status"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-uri", default=str(config.ARTIFACTS_DIR / "model"))
    parser.add_argument("--check-monitoring", action="store_true")
    args = parser.parse_args()

    model, metadata = load_explainable_model(args.model_uri)
    X, _ = load_dataset()
    checks: list[tuple[str, bool, str]] = []

    auc = metadata["metrics"]["test_roc_auc"]
    checks.append(("AUC test ≥ seuil", auc >= config.MIN_TEST_AUC, f"{auc:.3f} (seuil {config.MIN_TEST_AUC})"))

    err = additivity_error(model, X)
    checks.append(("Additivité SHAP", err < 1e-4, f"erreur max {err:.2e}"))

    values = model.shap_values(X)
    imp = global_importance(values, model.feature_names)
    top3 = imp["feature"].head(3).tolist()
    checks.append(("Variable dominante attendue", EXPECTED_TOP_FEATURE in top3, f"top-3 = {top3}"))

    half = len(X) // 2
    rho = spearmanr(np.abs(values[:half]).mean(0), np.abs(values[half:]).mean(0)).statistic
    checks.append(("Stabilité des importances (2 moitiés)", rho > 0.8, f"Spearman = {rho:.3f}"))

    stored = [d["feature"] for d in sorted(metadata["global_importance"], key=lambda d: d["rank"])][:5]
    checks.append(
        (
            "Importances consignées = recalculées",
            len(set(stored) & set(imp["feature"].head(5))) >= 4,
            f"consigné {stored}",
        )
    )

    if args.check_monitoring:
        path = config.ROOT / "monitoring" / "reports" / "drift_summary.json"
        summary = {r["scenario"]: r["overall_status"] for r in json.loads(path.read_text(encoding="utf-8"))}
        checks.append(("Monitoring : scénario stable sans alerte", summary.get("stable") != "alert", str(summary)))
        checks.append(("Monitoring : scénario dérivé en alerte", summary.get("drifted") == "alert", str(summary)))

    width = max(len(c[0]) for c in checks)
    for name, ok, detail in checks:
        print(f"[{'OK' if ok else 'ÉCHEC':>5}] {name:<{width}}  {detail}")
    failed = [c for c in checks if not c[1]]
    print(f"\n{len(checks) - len(failed)}/{len(checks)} contrôles réussis.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
