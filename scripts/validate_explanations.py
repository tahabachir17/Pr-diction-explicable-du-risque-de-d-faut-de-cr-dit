"""Porte de qualité CI : valide le modèle produit par train.py et ses explications.

Vérifie sur l'artefact réellement servi (artifacts/model) :
1. performance minimale (ROC AUC test) ;
2. additivité SHAP (base + Σ SHAP = logit(p)) ;
3. stabilité : l'importance globale recalculée = celle consignée à l'entraînement ;
4. top-3 cohérent avec les valeurs SHAP complètes ;
5. monitoring : un lot stable n'alerte pas, un lot dérivé est détecté.

Code retour 1 si une vérification échoue.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from credit_xai import config  # noqa: E402
from credit_xai.pyfunc import load_credit_model  # noqa: E402
from monitoring.psi import drift_summary  # noqa: E402
from monitoring.simulate_production import make_batch, score_batch  # noqa: E402

MIN_AUC = 0.70
MAX_ADDITIVITY_ERROR = 1e-3


def main() -> int:
    model, metadata, reference = load_credit_model(str(config.LOCAL_MODEL_DIR))
    ref_X, ref_shap, ref_p = config.split_reference(reference)
    checks: list[tuple[str, bool, str]] = []

    auc = metadata["metrics"]["roc_auc"]
    checks.append(("performance", auc >= MIN_AUC, f"ROC AUC = {auc:.3f} (min {MIN_AUC})"))

    shap_df = model.shap_values(ref_X)
    p = np.clip(model.predict_proba(ref_X), 1e-9, 1 - 1e-9)
    err = float(np.max(np.abs(model.expected_value + shap_df.sum(axis=1) - np.log(p / (1 - p)))))
    checks.append(("additivité SHAP", err < MAX_ADDITIVITY_ERROR, f"erreur max = {err:.2e}"))

    recomputed = shap_df.abs().mean()
    logged = pd.Series(metadata["global_importance"]).reindex(recomputed.index)
    diff = float((recomputed - logged).abs().max())
    checks.append(("reproductibilité importance globale", diff < 1e-4, f"écart max = {diff:.2e}"))

    same_ref = float(np.abs(shap_df.values - ref_shap.values).max())
    checks.append(("référence SHAP consignée", same_ref < 1e-5, f"écart max = {same_ref:.2e}"))

    ok_top = all(
        abs(r["top_factors"][0]["shap_value"]) >= max(abs(v) for v in r["shap_values"].values()) - 1e-6
        for r in model.explain(ref_X.iloc[:100])
    )
    checks.append(("top-3 = plus fortes contributions", ok_top, "100 demandeurs"))

    stable = score_batch(model, make_batch("stable", 500, seed=1))
    drift = score_batch(model, make_batch("drift", 500, seed=1))
    _, s_shap, _ = config.split_reference(stable)
    _, d_shap, _ = config.split_reference(drift)
    s_status = drift_summary(ref_shap, s_shap)["overall_status"]
    d_status = drift_summary(ref_shap, d_shap)["overall_status"]
    checks.append(("monitoring : lot stable non alerté", s_status != "drift", f"statut = {s_status}"))
    checks.append(("monitoring : dérive détectée", d_status == "drift", f"statut = {d_status}"))

    width = max(len(c[0]) for c in checks)
    for name, ok, detail in checks:
        print(f"[{'OK' if ok else 'FAIL'}] {name:<{width}}  {detail}")
    return 0 if all(c[1] for c in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
