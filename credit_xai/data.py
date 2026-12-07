"""Chargement et découpage du German Credit Dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from credit_xai import config


def coerce_types(X: pd.DataFrame) -> pd.DataFrame:
    """Impose des types stables (str pour les catégories, float pour les numériques)."""
    X = X.copy()
    for col in config.CATEGORICAL_FEATURES:
        X[col] = X[col].astype(str)
    for col in config.NUMERICAL_FEATURES:
        X[col] = X[col].astype(float)
    return X[config.CATEGORICAL_FEATURES + config.NUMERICAL_FEATURES]


def load_dataset(path: Path | str = config.DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """Retourne (X, y) avec y = 1 si le client est un mauvais payeur (défaut)."""
    df = pd.read_csv(path)
    missing = set(config.MODEL_FEATURES + [config.TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes dans le dataset : {sorted(missing)}")
    y = (df[config.TARGET] == config.POSITIVE_CLASS).astype(int).rename("default")
    return coerce_types(df), y


def split_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = config.TEST_SIZE,
    random_state: int = config.RANDOM_STATE,
):
    """Découpage stratifié train/test."""
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)


def category_levels(X: pd.DataFrame) -> dict[str, list[str]]:
    """Modalités observées de chaque variable catégorielle (utile pour l'API et les tests)."""
    return {col: sorted(X[col].unique().tolist()) for col in config.CATEGORICAL_FEATURES}
