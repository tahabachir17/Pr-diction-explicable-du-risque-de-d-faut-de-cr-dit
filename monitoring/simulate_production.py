"""Simule du trafic de production en appelant réellement l'API (/predict/batch).

Deux scénarios sont journalisés par l'API elle-même (entrées + valeurs SHAP) :
  - stable  : nouveaux clients tirés de la même population (lignes d'entraînement) ;
  - drifted : choc économique / nouveau segment de clientèle — davantage de comptes
              débiteurs, d'épargne faible, de crédits plus longs et plus élevés,
              de clients plus jeunes et de crédits « business ».

Usage : python -m monitoring.simulate_production [--n 400]
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from credit_xai import config
from credit_xai.data import load_dataset, split_dataset

LOG_DIR = config.ROOT / "monitoring" / "logs"


def stable_batch(X_pool: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    return X_pool.sample(n=n, replace=True, random_state=seed).reset_index(drop=True)


def drifted_batch(X_pool: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    X = X_pool.sample(n=n, replace=True, random_state=seed).reset_index(drop=True)

    def pick(p: float) -> np.ndarray:
        return rng.random(n) < p

    X.loc[pick(0.55), "checking_status"] = "<0"
    X.loc[pick(0.60), "savings_status"] = "<100"
    longer = pick(0.50)
    X.loc[longer, "duration"] = np.minimum(X.loc[longer, "duration"] + 12, 72)
    bigger = pick(0.50)
    X.loc[bigger, "credit_amount"] = (X.loc[bigger, "credit_amount"] * 1.8).round()
    X.loc[pick(0.30), "purpose"] = "business"
    younger = pick(0.50)
    X.loc[younger, "age"] = np.maximum(X.loc[younger, "age"] - 8, 19)
    return X


def send_through_api(X: pd.DataFrame, log_path: Path, chunk: int = 200) -> int:
    """Envoie les demandes à l'API ; l'API journalise elle-même chaque prédiction."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.unlink(missing_ok=True)
    os.environ["PREDICTION_LOG_PATH"] = str(log_path)
    os.environ.pop("DISABLE_PREDICTION_LOG", None)
    from fastapi.testclient import TestClient

    from app import app

    records = X.astype(object).to_dict("records")
    for rec in records:
        for key in config.NUMERICAL_FEATURES:
            rec[key] = int(rec[key]) if key != "credit_amount" else float(rec[key])
    with TestClient(app) as client:
        for start in range(0, len(records), chunk):
            resp = client.post("/predict/batch", json={"applications": records[start : start + chunk]})
            resp.raise_for_status()
    return len(records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=400, help="nombre de demandes par scénario")
    args = parser.parse_args()
    X, y = load_dataset()
    X_train, _, _, _ = split_dataset(X, y)  # la référence SHAP = jeu de test → pool disjoint
    for name, batch in (("stable", stable_batch(X_train, args.n, 1)), ("drifted", drifted_batch(X_train, args.n, 2))):
        n = send_through_api(batch, LOG_DIR / f"{name}.jsonl")
        print(f"[{name}] {n} prédictions servies et journalisées → monitoring/logs/{name}.jsonl")


if __name__ == "__main__":
    main()
