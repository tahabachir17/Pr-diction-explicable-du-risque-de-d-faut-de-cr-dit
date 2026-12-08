# Prédiction explicable du risque de défaut de crédit

Mini-projet MLOps & Cloud Computing (ENSAM Rabat, INDIA S5, 2026/2027).

Le système prédit le risque de défaut de paiement d'un demandeur de crédit (German Credit Dataset, UCI) et couvre les trois piliers de l'XAI :

| Pilier | Implémentation |
|---|---|
| **Explicabilité globale** | `shap.TreeExplainer` sur XGBoost : importance mean\|SHAP\|, beeswarm et dépendances, consignées dans MLflow à chaque entraînement |
| **Explicabilité locale** | `/predict` renvoie la probabilité, la décision et les **3 facteurs SHAP principaux**. En option, une explication en langage naturel (XAI + GenAI) |
| **Dérive des explications** | PSI sur les valeurs SHAP de production comparées à la référence consignée avec le modèle, plus un rapport Evidently et un endpoint `/monitoring/drift` |

```
Données ─► Entraînement + SHAP ─► MLflow Tracking / Registry ─► FastAPI ─► Monitoring des explications
               │                         │                          │                │
     Explication globale       Modèle + explainer +         Explication locale    PSI SHAP +
     (summary, importance)     référence SHAP (pyfunc)      (top-3 par requête)   Evidently
```

## Démarrage en 3 commandes

```bash
pip install -r requirements.txt
```

```bash
python train.py
```

```bash
uvicorn app:app
```

Ouvrir ensuite http://127.0.0.1:8000 pour l'interface web, ou http://127.0.0.1:8000/docs pour Swagger. Avec Docker : `docker build -t credit-risk-xai .` puis `docker run -p 8000:8000 credit-risk-xai`.

![Interface web](reports/screenshots/frontend_demo.png)

Pour aller plus loin :

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

```bash
python -m monitoring.simulate_production --scenario drift --n 500
```

```bash
python -m monitoring.run_monitoring --current monitoring/data/production_drift.parquet --log-mlflow
```

```bash
pytest -q
```

```bash
python scripts/validate_explanations.py
```

## Structure du dépôt

```
├── credit_xai/              # package : config, données, modèle + explainer, pyfunc MLflow, figures, narration GenAI
├── train.py                 # entraînement + SHAP + MLflow (tracking, registry, alias @champion)
├── app.py                   # API FastAPI (/predict, /predict/batch, /explain/global, /monitoring/drift)
├── static/index.html        # interface web servie sur / (HTML + JS, sans dépendance)
├── monitoring/
│   ├── psi.py               # PSI, classement d'importance, synthèse de dérive
│   ├── simulate_production.py  # lots « stable » et « drift »
│   └── run_monitoring.py    # rapports PSI (JSON/Markdown/PNG) + rapport Evidently + log MLflow
├── scripts/validate_explanations.py  # porte de qualité CI sur le modèle produit
├── tests/                   # pytest : PSI, cohérence des explications, API
├── notebooks/exploration.ipynb
├── reports/                 # figures SHAP, rapports de monitoring, RAPPORT.md
├── data/                    # german.data (UCI) + german_credit.csv décodé
├── Dockerfile
└── .github/workflows/ci.yml # lint → tests → validation des explications → build Docker
```

## API

| Méthode | Route | Description |
|---|---|---|
| GET | `/` | interface web : formulaire de prédiction, explication globale, monitoring de la dérive |
| GET | `/health` | état et version du modèle servi |
| POST | `/predict` | prédiction, décision et top-3 facteurs SHAP. `?narrative=true` ajoute un texte explicatif |
| POST | `/predict/batch` | jusqu'à 1000 demandeurs |
| GET | `/explain/global` | importance globale SHAP de la version servie |
| GET | `/monitoring/drift?last_n=500` | PSI des SHAP journalisés comparés à la référence du modèle |

Exemple :

```bash
curl -X POST "http://127.0.0.1:8000/predict?narrative=true" -H "Content-Type: application/json" -d "{\"checking_status\":\"<0\",\"duration\":48,\"credit_history\":\"existing paid\",\"purpose\":\"radio/tv\",\"credit_amount\":5951,\"savings_status\":\"<100\",\"employment\":\"1<=X<4\",\"installment_commitment\":2,\"other_parties\":\"none\",\"residence_since\":2,\"property_magnitude\":\"real estate\",\"age\":22,\"other_payment_plans\":\"none\",\"housing\":\"own\",\"existing_credits\":1,\"job\":\"skilled\",\"num_dependents\":1,\"own_telephone\":\"none\"}"
```

Réponse (extrait) :

```json
{
  "default_probability": 0.469,
  "prediction": 1,
  "decision": "refus",
  "threshold": 0.13,
  "base_value": -0.836,
  "top_factors": [
    {"feature": "duration", "value": 48, "shap_value": 0.954, "impact": "augmente le risque"},
    {"feature": "credit_amount", "value": 5951.0, "shap_value": -0.749, "impact": "diminue le risque"},
    {"feature": "checking_status", "value": "<0", "shap_value": 0.709, "impact": "augmente le risque"}
  ],
  "model_version": "models:/credit-risk-xai@champion",
  "narrative": "Probabilité de défaut estimée : 46.9% (seuil 13%) → décision recommandée : refus. ...",
  "narrative_source": "template"
}
```

![Swagger](reports/screenshots/api_docs.png)

Le modèle est chargé depuis `models:/credit-risk-xai@champion` (MLflow Registry), avec repli sur la copie locale `artifacts/model`. La variable `MODEL_URI` permet d'en imposer un autre. Chaque prédiction est journalisée (variables et SHAP) dans `logs/predictions.jsonl`, ce qui alimente la surveillance de dérive.

**XAI + GenAI** : avec `narrative=true`, la réponse inclut une explication rédigée. Par défaut, un gabarit déterministe la produit. Si une clé `ANTHROPIC_API_KEY` est définie, Claude reformule les facteurs SHAP, avec la consigne de n'utiliser que les facteurs fournis. Si l'appel échoue, le gabarit prend le relais.

## Résultats

| | |
|---|---|
| ROC AUC (test) | **0,794** (CV out-of-fold 0,768) |
| Seuil de décision (coût FN:FP = 5:1) | 0,13, rappel des défauts 0,89 |
| Erreur d'additivité SHAP | 4·10⁻⁶ |
| Top-3 global | solde du compte courant, durée, épargne |
| Dérive, lot stable | PSI SHAP max 0,038 → **STABLE** |
| Dérive, lot dégradé | PSI SHAP max 0,819 → **DRIFT** (7 variables) |

| Explication globale | Explication locale |
|---|---|
| ![beeswarm](reports/figures/shap_summary_beeswarm.png) | ![waterfall](reports/figures/shap_waterfall_example.png) |

| Dérive des explications (PSI SHAP) | MLflow : SHAP loggé avec le run |
|---|---|
| ![psi](reports/monitoring/production_drift/psi_shap.png) | ![mlflow](reports/screenshots/mlflow_artifacts.png) |

![MLflow registry](reports/screenshots/mlflow_registry.png)

## Choix de conception (résumé)

- **Encodage ordinal** plutôt que one-hot : une valeur SHAP par variable métier, donc des explications lisibles.
- **TreeExplainer exact** : environ 1 ms par demandeur, compatible avec le temps réel.
- **Explainer et référence SHAP dans le même modèle pyfunc** : chaque version du registry embarque son explainer et la distribution SHAP de référence utilisée par le monitoring. Aucune désynchronisation n'est possible.
- **Attributs sensibles exclus** (`personal_status`, `foreign_worker`).
- **Seuil optimisé sur le coût métier**, à partir de prédictions out-of-fold, donc sans fuite.
- **PSI sur SHAP** en plus du PSI sur les entrées : il détecte les changements de *raisonnement* du modèle, y compris sur des variables dont l'entrée n'a pas changé (effets d'interaction).

> Note Windows : si une politique *Smart App Control* bloque une DLL au premier import (`An Application Control policy has blocked this file`), relancez la commande : la vérification de réputation se fait au premier chargement. Pour SQLAlchemy, dont les extensions Cython peuvent rester bloquées, installez la version pur Python avec `DISABLE_SQLALCHEMY_CEXT=1 pip install --force-reinstall --no-binary sqlalchemy sqlalchemy==2.1.10`.

## Rapport

L'analyse complète (explication globale, exemple local, monitoring, choix de conception) se trouve dans [reports/RAPPORT.md](reports/RAPPORT.md).
