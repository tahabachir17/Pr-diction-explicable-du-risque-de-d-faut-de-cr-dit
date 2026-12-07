"""Génère des lots de « production » pour démontrer la surveillance de dérive.

- `stable` : ré-échantillonnage du jeu de test (même distribution) ;
- `drift`  : population dégradée (crédits plus longs et plus élevés, plus de
  comptes à découvert, moins d'épargne) — scénario de type récession.

Les lots sont scorés et expliqués par le modèle (valeurs SHAP incluses), au même
format que le journal de l'API.

Usage : python -m monitoring.simulate_production --scenario drift --n 500
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from credit_xai import config
from credit_xai.data import load_data, split_data
from credit_xai.model import CreditRiskModel


def make_batch(scenario: str, n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    _, X_test, _, _ = split_data(load_data())
    X = X_test.sample(n=n, replace=True, random_state=seed).reset_index(drop=True)
    if scenario == "stable":
        return X
    if scenario != "drift":
        raise ValueError(scenario)
    X["duration"] = np.clip((X["duration"] * rng.uniform(1.3, 1.9, n)).round(), 4, 72).astype(int)
    X["credit_amount"] = (X["credit_amount"] * rng.uniform(1.4, 2.2, n)).round()
    mask = rng.random(n) < 0.45
    X.loc[mask, "checking_status"] = "<0"
    mask = rng.random(n) < 0.40
    X.loc[mask, "savings_status"] = "<100"
    X["installment_commitment"] = np.clip(X["installment_commitment"] + rng.integers(0, 2, n), 1, 4)
    return X


def score_batch(model: CreditRiskModel, X: pd.DataFrame) -> pd.DataFrame:
    shap_df = model.shap_values(X)
    out = X.copy()
    for c in shap_df.columns:
        out[config.SHAP_PREFIX + c] = shap_df[c].values
    out[config.PROBA_COL] = model.predict_proba(X)
    return out


def main() -> None:
    from credit_xai.pyfunc import load_credit_model

    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=["stable", "drift"], default="drift")
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--model-uri", default=str(config.LOCAL_MODEL_DIR))
    args = parser.parse_args()

    model, _, _ = load_credit_model(args.model_uri)
    batch = score_batch(model, make_batch(args.scenario, args.n))
    out = config.ROOT / "monitoring" / "data" / f"production_{args.scenario}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    batch.to_parquet(out)
    print(f"{len(batch)} lignes -> {out}")


if __name__ == "__main__":
    main()
