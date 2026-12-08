import pytest
from fastapi.testclient import TestClient

EXAMPLE = {
    "checking_status": "<0", "duration": 48, "credit_history": "existing paid",
    "purpose": "radio/tv", "credit_amount": 5951, "savings_status": "<100",
    "employment": "1<=X<4", "installment_commitment": 2, "other_parties": "none",
    "residence_since": 2, "property_magnitude": "real estate", "age": 22,
    "other_payment_plans": "none", "housing": "own", "existing_credits": 1,
    "job": "skilled", "num_dependents": 1, "own_telephone": "none",
}


@pytest.fixture(scope="module")
def client(pyfunc_dir, tmp_path_factory, monkeypatch_module):
    log = tmp_path_factory.mktemp("logs") / "predictions.jsonl"
    monkeypatch_module.setenv("MODEL_URI", str(pyfunc_dir))
    monkeypatch_module.setenv("PREDICTION_LOG", str(log))
    monkeypatch_module.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch_module.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    import app as app_module

    with TestClient(app_module.app) as c:
        yield c


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def test_frontend_is_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "/predict" in r.text and "/monitoring/drift" in r.text


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_returns_prediction_and_top3(client):
    r = client.post("/predict", json=EXAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["default_probability"] <= 1
    assert body["decision"] in {"accord", "refus"}
    assert len(body["top_factors"]) == 3
    assert {"feature", "value", "shap_value", "impact"} <= set(body["top_factors"][0])


def test_predict_rejects_unknown_category(client):
    bad = {**EXAMPLE, "checking_status": "millionnaire"}
    assert client.post("/predict", json=bad).status_code == 422


def test_predict_rejects_missing_field(client):
    bad = {k: v for k, v in EXAMPLE.items() if k != "age"}
    assert client.post("/predict", json=bad).status_code == 422


def test_narrative_template_fallback(client):
    r = client.post("/predict?narrative=true", json=EXAMPLE)
    body = r.json()
    assert body["narrative_source"] == "template"
    assert "Probabilité de défaut" in body["narrative"]


def test_explain_global(client):
    body = client.get("/explain/global").json()
    assert "checking_status" in body["global_importance"]
    assert body["excluded_sensitive_features"] == ["personal_status", "foreign_worker"]


def test_batch_then_drift_endpoint(client):
    batch = [{**EXAMPLE, "duration": 6 + i % 40, "credit_amount": 1000 + 150 * i} for i in range(40)]
    r = client.post("/predict/batch", json=batch)
    assert r.status_code == 200 and len(r.json()) == 40
    drift = client.get("/monitoring/drift").json()
    assert drift["n_current"] >= 40
    assert drift["overall_status"] in {"stable", "warning", "drift"}
    assert len(drift["shap_psi"]) == 18
