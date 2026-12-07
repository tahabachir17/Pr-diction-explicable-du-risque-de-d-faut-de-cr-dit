"""Fixtures : un modèle entraîné une seule fois par session, dans un MLflow isolé (tmp)."""

from __future__ import annotations

import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import pytest  # noqa: E402

from credit_xai import config  # noqa: E402
from credit_xai.data import load_dataset, split_dataset  # noqa: E402


@pytest.fixture(scope="session")
def dataset():
    X, y = load_dataset()
    X_train, X_test, y_train, y_test = split_dataset(X, y)
    return {"X": X, "y": y, "X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test}


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    """Entraînement complet (MLflow + Registry) dans un répertoire temporaire."""
    import train

    root = tmp_path_factory.mktemp("training")
    tracking_uri = f"sqlite:///{root / 'mlflow.db'}"
    os.environ["MLFLOW_TRACKING_URI"] = tracking_uri
    summary = train.run_training(
        params={"n_estimators": 150},
        tracking_uri=tracking_uri,
        artifacts_dir=root / "artifacts",
        register=True,
        log_kernel_explanation=True,
    )
    summary["tracking_uri"] = tracking_uri
    summary["artifacts_dir"] = root / "artifacts"
    return summary


@pytest.fixture(scope="session")
def explainable(trained):
    from credit_xai.model import load_explainable_model

    model, metadata = load_explainable_model(trained["local_model_path"])
    return model, metadata


@pytest.fixture()
def api_client(trained, explainable, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    import app as app_module

    monkeypatch.setattr(config, "ARTIFACTS_DIR", trained["artifacts_dir"])
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(tmp_path / "predictions.jsonl"))
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "GENAI_ENABLED", "DISABLE_PREDICTION_LOG"):
        monkeypatch.delenv(var, raising=False)
    app_module.state.model, app_module.state.metadata = explainable
    app_module.state.model_uri = trained["local_model_path"]
    with TestClient(app_module.app) as client:
        yield client


@pytest.fixture()
def application(dataset):
    """Une demande valide au format JSON de l'API."""
    row = dataset["X_test"].iloc[0].to_dict()
    for key in config.NUMERICAL_FEATURES:
        row[key] = float(row[key]) if key == "credit_amount" else int(row[key])
    return row
