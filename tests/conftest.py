import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def trained():
    """Entraîne une fois le modèle (sans MLflow) pour toute la session de tests."""
    from train import train

    return train()


@pytest.fixture(scope="session")
def model(trained):
    return trained["model"]


@pytest.fixture(scope="session")
def pyfunc_dir(trained, tmp_path_factory):
    """Modèle pyfunc complet (pipeline + explainer + référence) dans un dossier temporaire."""
    import mlflow.pyfunc

    from credit_xai import config
    from credit_xai.pyfunc import CreditRiskPyfunc
    from train import save_local_artifacts

    base = tmp_path_factory.mktemp("model")
    paths = save_local_artifacts(trained, base / "artifacts")
    out = base / "pyfunc"
    mlflow.pyfunc.save_model(
        path=str(out), python_model=CreditRiskPyfunc(),
        artifacts={k: str(v) for k, v in paths.items()},
        code_paths=[str(config.ROOT / "credit_xai")],
    )
    return out
