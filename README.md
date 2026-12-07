# Prédiction explicable du risque de défaut de crédit

[![CI](https://github.com/tahabachir17/Pr-diction-explicable-du-risque-de-d-faut-de-cr-dit/actions/workflows/ci.yml/badge.svg)](https://github.com/tahabachir17/Pr-diction-explicable-du-risque-de-d-faut-de-cr-dit/actions/workflows/ci.yml)

Mini-projet *MLOps et Cloud computing* (ENSAM Rabat, filière INDIA, 2026/2027).

Le système prédit le risque de défaut de paiement d'une demande de crédit (German Credit Dataset), **justifie chaque décision avec SHAP** et intègre l'explicabilité dans toute la chaîne MLOps :

- chaque version de modèle consigne automatiquement ses explications dans MLflow ;
- le modèle enregistré au Registry **embarque son explainer** ;
- l'API retourne la prédiction avec ses 3 principaux facteurs SHAP ;
- la **distribution des explications est surveillée en production** (PSI + Evidently).

```mermaid
flowchart LR
    D[(German Credit<br/>1 000 clients)] --> T[train.py<br/>XGBoost + CV + seuil métier]
    T --> S[SHAP TreeExplainer]
    S -->|summary, waterfall,<br/>importances, référence SHAP| M[(MLflow Tracking)]
    T -->|pyfunc modèle + explainer<br/>tags SHAP, alias champion| R[(MLflow Registry)]
    R --> A[FastAPI app.py<br/>/predict → proba + top-3 SHAP]
    A -->|journal entrées + SHAP| L[(monitoring/logs)]
    L --> P[monitoring/<br/>PSI SHAP + Evidently]
    P -->|métriques de dérive| M
```

## Démarrage en 3 commandes

Avec Python 3.11 :

```bash
pip install -r requirements.txt
python train.py                      # entraînement + SHAP + MLflow Tracking/Registry (~10 s)
uvicorn app:app --port 8000          # API sur http://localhost:8000/docs
```

Avec Docker (le modèle est entraîné pendant le build) :

```bash
docker build -t credit-xai . && docker run -p 8000:8000 credit-xai
```

Commandes complémentaires :

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db        # runs, artefacts SHAP, Model Registry
python -m monitoring.simulate_production                  # trafic "stable" et "drifted" envoyé à l'API
python -m monitoring.run_monitoring                       # PSI des SHAP + rapports Evidently + run MLflow
python scripts/validate_explanations.py --check-monitoring  # quality gate des explications
pip install -r requirements-dev.txt && pytest             # 36 tests
```

## L'API

| Méthode | Endpoint | Rôle |
|---|---|---|
| `GET` | `/health` | état du service, version du modèle chargé |
| `GET` | `/model/info` | métriques, seuil de décision, explication globale (top features SHAP) |
| `POST` | `/predict` | **probabilité de défaut + décision + top-3 facteurs SHAP** + explication textuelle |
| `POST` | `/predict/batch` | idem pour 1 à 1 000 demandes |
| `POST` | `/explain/narrative` | explication rédigée par un LLM (XAI + GenAI), repli sur template sans clé |
| `GET` | `/monitoring/drift` | PSI des valeurs SHAP des prédictions servies par rapport à la référence |

Le modèle chargé est soit l'export local `artifacts/model`, soit celui du Registry si l'on définit `MODEL_URI=models:/credit-risk-xai@champion`. Les entrées sont validées par Pydantic : une modalité inconnue ou une valeur hors bornes renvoie une erreur 422.

```bash
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' -d @tests/sample_request.json
```

```json
{
  "probability_default": 0.631,
  "prediction": 1,
  "decision": "high_risk",
  "threshold": 0.13,
  "base_value": -0.843,
  "base_probability": 0.301,
  "top_factors": [
    {"rank": 1, "feature": "duration", "label": "Durée du crédit (mois)", "value": 48, "shap_value": 0.837, "direction": "increases_risk"},
    {"rank": 2, "feature": "checking_status", "label": "Solde du compte courant", "value": "<0", "shap_value": 0.596, "direction": "increases_risk"},
    {"rank": 3, "feature": "installment_commitment", "label": "Taux d'effort (mensualité / revenu)", "value": 2, "shap_value": -0.337, "direction": "decreases_risk"}
  ],
  "explanation": "Probabilité de défaut estimée : 63.1% (seuil de décision 13%, moyenne du portefeuille 30.1%) → risque élevé de défaut ...",
  "model_version": "credit-risk-xai@2026-12-07T20:32:38"
}
```

Les valeurs SHAP sont en **log-odds** : `base_value + Σ SHAP = logit(probability_default)`. Une valeur positive augmente le risque.

Pour activer l'explication par LLM (`/explain/narrative`), définir `ANTHROPIC_API_KEY`. Sans clé, l'endpoint renvoie une explication déterministe générée par template (`narrative_source: "template"`).

## Résultats

| | |
|---|---|
| AUC test / AUC CV 5 plis | **0.804** / 0.783 ± 0.031 |
| Rappel des défauts au seuil métier (0.13) | 0.883 |
| Erreur d'additivité SHAP | 2·10⁻⁶ |
| Top-5 SHAP | checking_status, duration, credit_amount, purpose, credit_history |
| Monitoring, scénario stable | PSI SHAP max 0.14 (sous le seuil de bruit) → **stable** |
| Monitoring, scénario dérivé | PSI SHAP max 0.75 sur 6 variables → **alerte** |

Le seuil de décision (0.13) minimise le coût métier du dataset : accorder un crédit à un mauvais payeur coûte 5, refuser un bon payeur coûte 1. L'analyse complète se trouve dans le [rapport](rapport/RAPPORT.md) et le [notebook](notebooks/01_exploration_et_shap.ipynb).

## Captures d'écran

**Explication globale** (beeswarm SHAP) et **explication locale** (waterfall du client le plus risqué) :

<p float="left">
  <img src="reports/figures/shap_summary_beeswarm.png" width="49%"/>
  <img src="reports/figures/shap_waterfall_risky.png" width="49%"/>
</p>

**API** : réponse réelle de `POST /predict` dans Swagger :

<img src="reports/screenshots/api_predict_response.png" width="80%"/>

**MLflow** : artefacts SHAP du run, puis version du Registry avec l'explication globale en description, les tags SHAP et l'alias `champion` :

<p float="left">
  <img src="reports/screenshots/mlflow_shap_artifacts.png" width="49%"/>
  <img src="reports/screenshots/mlflow_registry_version.png" width="49%"/>
</p>

**Monitoring de la dérive des explications** : PSI des valeurs SHAP par scénario, puis rapport Evidently du scénario dérivé :

<p float="left">
  <img src="reports/figures/shap_psi_by_scenario.png" width="49%"/>
  <img src="reports/screenshots/evidently_shap_drift.png" width="49%"/>
</p>

## Structure du dépôt

```
├── train.py                     entraînement + SHAP + MLflow Tracking/Registry
├── app.py                       API FastAPI (prédiction + top-3 SHAP + GenAI + drift)
├── credit_xai/
│   ├── config.py                chemins, variables, hyperparamètres, seuils
│   ├── data.py                  chargement / découpage du dataset
│   ├── model.py                 pipeline XGBoost + modèle pyfunc « modèle + explainer »
│   ├── explain.py               SHAP : local, top-k, importance globale, additivité
│   └── genai.py                 explication en langage naturel (Claude, repli template)
├── monitoring/
│   ├── psi.py                   PSI (+ plancher de bruit χ²), dérive des importances
│   ├── evidently_report.py      rapports Evidently (SHAP + données)
│   ├── simulate_production.py   trafic stable / dérivé envoyé à l'API
│   ├── run_monitoring.py        orchestration + figures + log MLflow
│   ├── logs/                    journaux de prédictions (scénarios de démo)
│   └── reports/                 exemple de rapport (Markdown, JSON, HTML Evidently)
├── scripts/validate_explanations.py   quality gate exécuté en CI
├── tests/                       pytest : explications, API, PSI, données
├── notebooks/01_exploration_et_shap.ipynb
├── rapport/RAPPORT.md           rapport d'analyse
├── reports/figures, reports/screenshots
├── data/german_credit.csv       German Credit (UCI / OpenML credit-g)
├── Dockerfile, requirements.txt, requirements-dev.txt, pyproject.toml
└── .github/workflows/ci.yml     lint → tests → train → monitoring → validation → Docker
```

## CI

Le workflow [`.github/workflows/ci.yml`](.github/workflows/ci.yml) enchaîne trois jobs :

1. **lint** : `ruff check` et `ruff format --check` ;
2. **test** : pytest (36 tests), entraînement complet avec MLflow, simulation de trafic via l'API, monitoring, puis validation des explications. Les rapports sont publiés comme artefacts ;
3. **docker** : build de l'image, puis smoke test de `/predict` sur le conteneur.

La validation des explications fait échouer la CI si l'une de ces conditions n'est pas remplie :

- AUC ≥ 0.70 ;
- additivité SHAP exacte ;
- `checking_status` dans le top-3 des variables ;
- importances stables entre deux moitiés des données ;
- le détecteur ne déclenche pas d'alerte sur le scénario stable et en déclenche une sur le scénario dérivé.
