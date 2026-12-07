# Rapport : prédiction explicable du risque de défaut de crédit

*Module MLOps & Cloud Computing, ENSAM Rabat, filière INDIA, S5 2026/2027.*

Tous les chiffres ci-dessous sont produits par `python train.py` et `python -m monitoring.run_monitoring` sur le dépôt tel quel (graine 42). On peut les reproduire à l'identique.

---

## 1. Données et modèle

**Jeu de données** : German Credit (UCI Statlog), 1 000 demandeurs, 20 attributs, 30 % de mauvais payeurs. Les codes UCI (`A11`, `A43`, …) sont décodés en libellés lisibles (`data/german_credit.csv`), pour que les explications parlent le langage métier.

**Choix de conception**

| Décision | Justification |
|---|---|
| **XGBoost** (300 arbres, profondeur 3, lr 0,05) | État de l'art sur données tabulaires ; arbres peu profonds donc interactions limitées et explications plus stables |
| **Encodage ordinal** des catégorielles (ordre naturel pour solde, épargne, ancienneté) | Une variable d'origine reçoit **une seule** valeur SHAP. Avec un one-hot, l'importance de « solde du compte » serait éclatée en 4 colonnes illisibles |
| **`shap.TreeExplainer`** (exact, sans données de fond) | Calcul polynomial exact pour les arbres : environ 1 ms par demandeur, compatible avec une API temps réel. KernelExplainer serait approximatif et environ 1 000 fois plus lent |
| **Exclusion de `personal_status` et `foreign_worker`** | Ces attributs encodent le sexe et la nationalité. Les exclure évite une discrimination directe (RGPD, principe d'équité en crédit). SHAP permet ensuite d'auditer que des proxys (âge, logement) ne prennent pas un poids excessif |
| **Seuil de décision optimisé par coût** | La matrice de coût officielle du jeu de données pénalise 5 fois plus l'octroi à un mauvais payeur. Le seuil est choisi sur des prédictions *out-of-fold* (5 plis) du jeu d'entraînement, donc sans fuite du jeu de test |

**Performances (jeu de test, 300 demandeurs, stratifié)**

| Métrique | Valeur |
|---|---:|
| ROC AUC | **0,794** (CV out-of-fold : 0,768) |
| PR AUC | 0,649 |
| Seuil optimal (coût 5:1) | 0,13 |
| Rappel des mauvais payeurs | 0,889 |
| Précision | 0,444 |
| Coût métier moyen / demandeur | 0,500 |

Le seuil bas (0,13, proche du seuil bayésien théorique 1/(1+5) ≈ 0,17) reflète l'asymétrie des coûts. On capte 89 % des défauts, au prix de 60 % de refus sur le test. Ce seuil est un **paramètre métier** journalisé dans MLflow (`params.threshold`) et dans les métadonnées du modèle. Il peut être ajusté selon l'appétit au risque, sans réentraînement.

---

## 2. Explicabilité globale

![Importance globale](figures/shap_importance_bar.png)

| Rang | Variable | mean\|SHAP\| (log-odds) |
|---:|---|---:|
| 1 | checking_status (solde du compte courant) | 0,755 |
| 2 | duration (durée du crédit) | 0,432 |
| 3 | savings_status (épargne) | 0,374 |
| 4 | credit_amount (montant) | 0,351 |
| 5 | credit_history (historique) | 0,293 |
| 6 | employment (ancienneté emploi) | 0,293 |

![Beeswarm SHAP](figures/shap_summary_beeswarm.png)

**Interprétation**

- **Le solde du compte courant domine** : son importance vaut près du double de la deuxième variable. Un compte à découvert (`<0`, code ordinal le plus bas, points bleus à droite du beeswarm) pousse fortement vers le défaut. L'absence de compte courant (`no checking`, code le plus élevé, points rouges à gauche) est au contraire le signal le plus rassurant. Ce résultat est cohérent avec la littérature sur ce jeu de données.
- **Durée et montant** : la contribution de la durée croît de façon quasi monotone (voir `figures/shap_dependence_duration.png`). Au-delà d'environ 24 mois, elle devient positive. Le montant agit de façon non linéaire : les petits montants comme les très gros montants augmentent le risque.
- **Épargne** : une épargne inférieure à 100 DM augmente le risque. Une épargne « inconnue » ou supérieure à 1 000 DM le réduit.
- **Anomalie connue** : `credit_history = critical/other existing credit` *réduit* le risque prédit, ce qui paraît contre-intuitif. Il s'agit d'un biais de sélection documenté du German Credit : les clients ayant déjà des crédits ailleurs ont été filtrés en amont par la banque. SHAP rend ce comportement visible, et c'est précisément le type d'artefact qu'un analyste crédit doit discuter avant une mise en production.
- **Équité** : `age` n'arrive qu'en 12ᵉ position (0,137) et `housing` en 11ᵉ. Aucun proxy des attributs exclus ne domine.

Ces importances sont journalisées dans MLflow sous forme de métriques (`shap_importance.<variable>`), ce qui permet de **comparer le raisonnement de deux versions de modèle** dans l'interface MLflow, au même titre que leurs AUC.

---

## 3. Explicabilité locale

Chaque appel à `/predict` renvoie la probabilité, la décision et les **3 facteurs SHAP les plus influents**. La propriété d'efficience de SHAP est vérifiée en CI : `base_value + Σ SHAP = logit(p)`, avec une erreur maximale mesurée de 4·10⁻⁶.

**Exemple 1 : demandeur le plus risqué du jeu de test** (p = 0,94, refus)

![Waterfall](figures/shap_waterfall_example.png)

Partant du risque moyen (log-odds −0,84, soit p ≈ 0,30), on arrive à +2,76 (p ≈ 0,94) en cumulant : durée de 48 mois (+0,83), locataire (+0,67), compte à découvert (+0,67), moins d'un an d'ancienneté (+0,47) et épargne inférieure à 100 DM (+0,44). La décision s'explique par un **cumul de fragilités**, sans qu'un facteur isolé suffise.

**Exemple 2 : demandeur le moins risqué** (p = 0,007, accord) : durée de 4 mois (−1,29), pas de compte courant (−0,94), historique « critical » (−0,60, cf. anomalie ci-dessus), ancienneté (−0,45).

**Réponse de l'API** (requête d'exemple du README) :

```json
{
  "default_probability": 0.469,
  "decision": "refus",
  "threshold": 0.13,
  "top_factors": [
    {"feature": "duration",        "value": 48,     "shap_value":  0.954, "impact": "augmente le risque"},
    {"feature": "credit_amount",   "value": 5951.0, "shap_value": -0.749, "impact": "diminue le risque"},
    {"feature": "checking_status", "value": "<0",   "shap_value":  0.709, "impact": "augmente le risque"}
  ],
  "model_version": "models:/credit-risk-xai@champion"
}
```

**XAI + GenAI** : avec `?narrative=true`, l'API transforme ces facteurs en texte destiné au client. Un gabarit déterministe est utilisé par défaut. Si une clé API Anthropic est configurée, Claude reformule le texte, avec un prompt qui lui interdit d'invoquer d'autres causes que les facteurs SHAP fournis. Le LLM ne fait que *verbaliser* une explication calculée, il ne l'invente pas. C'est la condition pour qu'une explication générée reste fidèle au modèle. En cas d'échec ou de refus, l'API revient automatiquement au gabarit.

---

## 4. Intégration MLOps

| Exigence | Implémentation |
|---|---|
| MLflow logging des SHAP | Métriques `shap_importance.*` et `shap_additivity_max_error`, figures (`explanations/figures/`), CSV d'importance, table SHAP de référence. En plus, `mlflow.shap.log_explanation` (logging natif en une ligne, dossier `model_explanations_shap/`) |
| Explainer consigné avec le modèle | Modèle **pyfunc** `CreditRiskPyfunc` dont les artefacts sont : `pipeline.joblib`, `explainer.joblib` (TreeExplainer), `metadata.json` (seuil, importance) et `reference_shap.parquet`. Modèle, explainer et référence de monitoring sont donc **versionnés ensemble** et ne peuvent pas se désynchroniser |
| Registry | Enregistrement automatique (`credit-risk-xai`), alias `@champion`, tags de version `top3_shap` et `roc_auc`. L'API charge `models:/credit-risk-xai@champion`, avec repli sur `artifacts/model` |
| Journalisation production | Chaque prédiction (variables, SHAP, probabilité, URI du modèle) est ajoutée à `logs/predictions.jsonl` |
| CI | `.github/workflows/ci.yml` : ruff, puis pytest (25 tests), puis entraînement et `validate_explanations.py` (7 portes), puis build Docker et smoke test de `/predict` |

![Run MLflow](screenshots/mlflow_run.png)

---

## 5. Surveillance de la dérive des explications

**Méthode** : on calcule le PSI (Population Stability Index) **sur les valeurs SHAP** de chaque variable, entre la référence consignée avec le modèle (jeu de test) et la production. Le découpage utilise des déciles de la référence avec classes extrêmes ouvertes. Seuils : 0,10 (alerte modérée) et 0,25 (dérive). Le rapport inclut aussi le PSI des variables numériques, le PSI du score et la corrélation de Spearman des rangs d'importance. Un rapport Evidently `DataDriftPreset`, appliqué aux colonnes SHAP, complète l'analyse.

**Pourquoi surveiller les SHAP plutôt que seulement les entrées ?** Une dérive des entrées sur une variable peu utilisée par le modèle est sans conséquence. À l'inverse, une variation modeste d'une variable dominante, ou un changement de *combinaison* de variables, peut modifier fortement les décisions. Le PSI sur SHAP mesure directement ce qui compte : **le changement de raisonnement du modèle** sur la population servie.

**Expérience** : deux lots de 500 demandeurs (`monitoring/simulate_production.py`).

| Lot | Statut | PSI SHAP max | PSI du score | Spearman des rangs |
|---|---|---:|---:|---:|
| `stable` (ré-échantillonnage du test) | **STABLE** | 0,038 | 0,010 | 0,998 |
| `drift` (crédits ×1,3–1,9 en durée et ×1,4–2,2 en montant, 45 % de comptes à découvert, 40 % d'épargne <100) | **DRIFT** | 0,819 | 0,463 | 0,981 |

![PSI SHAP drift](monitoring/production_drift/psi_shap.png)

**Lecture du scénario de dérive**

- Les variables perturbées dérivent logiquement : `savings_status` (0,82), `duration` (0,60), `checking_status` (0,43), `installment_commitment` (0,32).
- **Constat clé** : `num_dependents` (0,43), `own_telephone` (0,35) et `other_parties` (0,30) dérivent aussi, alors que **la simulation n'a pas modifié ces variables** (PSI d'entrée de `num_dependents` = 0,000). Leurs contributions SHAP ont bougé à cause des interactions apprises par les arbres avec les variables perturbées. Un monitoring classique des entrées ne l'aurait pas vu. Le monitoring des explications le détecte. De même, `installment_commitment` reste « stable » en entrée (PSI 0,09) mais dérive en SHAP (0,32).
- Inversement, `credit_amount` a un PSI d'entrée de 0,58 (dérive forte) mais un PSI SHAP de seulement 0,16. Le modèle est peu sensible aux montants élevés supplémentaires, et l'impact réel sur les décisions est plus faible que ce que laisserait croire la dérive des données.
- Le classement global reste proche (Spearman 0,98, top-5 inchangé à une permutation près). La dérive porte sur la *distribution* des contributions, pas sur la hiérarchie des facteurs.

Rapports complets : `reports/monitoring/production_{stable,drift}/` (`psi_report.md`, `psi_report.json`, `evidently_shap_drift.html`). Ils sont aussi loggés dans l'expérience MLflow `credit-risk-xai-monitoring`. En production, `GET /monitoring/drift` calcule le même rapport sur les N dernières prédictions journalisées. Un ordonnanceur (cron, Airflow) peut déclencher une alerte ou un réentraînement dès que `overall_status = drift`.

---

## 6. Validation de la cohérence des explications (tests)

| Test | Ce qu'il garantit |
|---|---|
| Additivité SHAP (tolérance 10⁻³) | Les explications reconstruisent exactement la prédiction |
| Une valeur SHAP par variable d'origine | Lisibilité, pas d'éclatement one-hot |
| Top-3 = plus fortes \|contributions\|, signe et libellé cohérents | L'API n'affiche pas de facteurs erronés |
| Déterminisme | Une même demande donne toujours la même explication (auditabilité) |
| Cohérence métier : `checking_status <0` en moyenne > 0, `no checking` < 0 ; Spearman(durée, SHAP durée) > 0,5 | Le modèle raisonne dans le sens attendu par les experts |
| Perturbation locale (passer à `<0` augmente p et le SHAP du solde) | Sensibilité correcte au niveau individuel |
| Importance globale plausible (solde dans le top-5) | Garde-fou contre une régression silencieuse |
| CI `validate_explanations.py` | Mêmes vérifications sur l'**artefact réellement servi**, plus la reproductibilité de l'importance consignée, plus « lot stable non alerté / lot dérivé détecté » |

---

## 7. Limites et pistes

- **Taille du jeu de données** (1 000 lignes) : les estimations de PSI sur des lots de 300 à 500 lignes restent bruitées. En production, il faudrait des fenêtres glissantes plus larges et un test de significativité (bootstrap) avant d'alerter.
- **Biais historiques** : le modèle reproduit les décisions passées de la banque (cf. l'anomalie `credit_history`). Un audit d'équité (parité des taux de refus par tranche d'âge) devrait compléter SHAP.
- **Interactions** : TreeExplainer peut fournir les valeurs d'interaction SHAP. Leur suivi expliquerait directement la dérive « indirecte » observée sur `num_dependents`.
- **Passage à l'échelle** : Home Credit Default Risk (300 000 lignes) avec LightGBM. Le code est agnostique au modèle d'arbres, seuls `config.py` et `data.py` seraient à adapter.

## Références

1. Molnar, C. *Interpretable Machine Learning*.
2. Lundberg, S. M. & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. NeurIPS.
3. MLflow Documentation : `mlflow.shap`.
4. Azure Databricks, *MLOps workflows*, Microsoft Learn.
5. *XAI Observability: Monitoring Explainability Drift in Production Models*, Zenodo (2026).
