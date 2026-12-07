"""Chargement et préparation du German Credit Dataset."""

from __future__ import annotations

import urllib.request

import pandas as pd
from sklearn.model_selection import train_test_split

from credit_xai import config


def _download_raw() -> None:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(config.UCI_URL, config.RAW_DATA_PATH)  # noqa: S310


def build_csv() -> pd.DataFrame:
    """Décode le fichier UCI brut (codes Axx) en un CSV lisible."""
    if not config.RAW_DATA_PATH.exists():
        _download_raw()
    df = pd.read_csv(config.RAW_DATA_PATH, sep=r"\s+", header=None, names=config.RAW_COLUMNS)
    for col, mapping in config.CODEBOOK.items():
        df[col] = df[col].map(mapping)
    df[config.TARGET] = (df.pop("class") == 2).astype(int)
    df.to_csv(config.CSV_DATA_PATH, index=False)
    return df


def load_data() -> pd.DataFrame:
    if config.CSV_DATA_PATH.exists():
        return pd.read_csv(config.CSV_DATA_PATH)
    return build_csv()


def split_data(df: pd.DataFrame, test_size: float = 0.3):
    X = df[config.FEATURES]
    y = df[config.TARGET]
    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=config.RANDOM_STATE
    )
