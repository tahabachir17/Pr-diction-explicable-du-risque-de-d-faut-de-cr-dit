# Rapport : prédiction explicable du risque de défaut de crédit

Module *MLOps et Cloud computing* (Pr. El Qadi), ENSAM Rabat, filière INDIA, A.U. 2026/2027.

Auteurs : *à compléter*

---

## 1. Objectif

Le projet construit un système de scoring crédit qui ne se contente pas de prédire : chaque décision est justifiée, et ces justifications sont versionnées puis surveillées comme le modèle lui-même. Le travail couvre les trois piliers de l'XAI :

| Pilier | Réalisation |
|---|---|
| Explicabilité globale | importances SHAP (mean \|SHAP\|), beeswarm, effets par modalité et dépendances, consignés dans MLflow à chaque entraînement |
| Explicabilité locale | valeurs SHAP de chaque prédiction ; l'API retourne le top-3 des facteurs et une explication textuelle |
| Surveillance de la dérive des explications | PSI des valeurs SHAP de production comparées à une référence, avec rapports Evidently et alertes consignées dans MLflow |

S'y ajoute un volet **XAI + GenAI** : un LLM reformule l'explication SHAP en texte destiné à un conseiller bancaire.

## 2. Données et modèle

**Données.** Le German Credit Dataset (UCI, version OpenML `credit-g`) compte 1 000 demandes de crédit, 20 variables (7 numériques, 13 catégorielles) et 30 % de défauts. Le découpage train/test est stratifié (800/200, graine 42).

**Pré-traitement.** Les variables catégorielles sont encodées en **ordinal** (une colonne par variable) plutôt qu'en one-hot. On obtient ainsi **une valeur SHAP par variable métier** : « solde du compte courant : +0.65 » au lieu de quatre contributions éparpillées sur des colonnes indicatrices. Les arbres de décision n'exigent pas d'ordre sémantique entre les modalités, donc cet encodage ne dégrade pas le modèle.

**Modèle.** XGBoost (300 arbres, profondeur 3, taux d'apprentissage 0.05, sous-échantillonnage 0.8). Les arbres peu profonds limitent le sur-apprentissage sur 800 lignes, et TreeExplainer calcule des valeurs SHAP **exactes** en temps polynomial.

**Seuil de décision.** La documentation du dataset fournit une matrice de coût : accorder un crédit à un mauvais payeur coûte 5, refuser un bon payeur coûte 1. Le seuil est choisi pour minimiser ce coût sur les prédictions *out-of-fold* de la validation croisée 5 plis, donc sans toucher au jeu de test. On obtient **0.13**, proche de l'optimum théorique 1/(1+5) ≈ 0.17 pour un modèle bien calibré.

| Métrique (jeu de test) | Valeur |
|---|---|
| AUC ROC (CV 5 plis) | 0.783 ± 0.031 |
| **AUC ROC (test)** | **0.804** |
| Rappel des défauts | 0.883 |
| Précision | 0.414 |
| F1 | 0.564 |
| Brier score | 0.157 |
| Coût métier moyen par dossier | 0.550 |

L'exactitude (0.59) est volontairement sacrifiée au profit du rappel : le seuil bas fait que 88 % des mauvais payeurs sont détectés, ce qui correspond à la matrice de coût.

## 3. Explication globale

![beeswarm](../reports/figures/shap_summary_beeswarm.png)

| Rang | Variable | mean \|SHAP\| (log-odds) |
|---|---|---|
| 1 | `checking_status` (solde du compte courant) | 0.654 |
| 2 | `duration` (durée du crédit) | 0.471 |
| 3 | `credit_amount` (montant) | 0.382 |
| 4 | `purpose` (objet du crédit) | 0.294 |
| 5 | `credit_history` (historique) | 0.275 |
| 6 | `savings_status` (épargne) | 0.273 |

**Interprétation.**

- **Le solde du compte courant domine.** Un compte débiteur (`<0`) ajoute en moyenne +0.64 log-odds. L'absence de compte courant (`no checking`) en retire près d'un (−0.98). Ce dernier résultat est contre-intuitif mais documenté sur ce dataset : ces clients ont souvent d'autres relations bancaires stables.
- **La durée et le montant augmentent le risque de façon monotone.** Le graphique de dépendance montre un effet d'interaction : une durée longue pèse davantage quand le montant est élevé.
- **L'épargne protège.** `>=1000` et `no known savings` ont une contribution moyenne d'environ −0.55 à −0.63.
- **L'objet du crédit compte.** Un véhicule d'occasion (−0.88) ou une reconversion (−0.62) réduisent le risque. L'éducation (+0.51) et une voiture neuve (+0.24) l'augmentent.

![SHAP par modalité](../reports/figures/shap_by_category.png)

**Lecture critique.**

1. SHAP décrit le **comportement du modèle**, pas une causalité : « pas de compte courant ⇒ moins de risque » reflète une corrélation du dataset.
2. `personal_status` (qui mêle sexe et situation familiale) arrive en 7ᵉ position et `foreign_worker` figure aussi parmi les variables. Ce sont des **caractéristiques protégées**. L'explicabilité rend ce biais *visible*, ce qui constitue un argument en sa faveur. En production réelle, il faudrait retirer ces variables ou contrôler l'équité ; nous les conservons ici pour rester fidèles au dataset de référence. Le prompt GenAI interdit de les présenter comme des leviers d'amélioration.
3. Dans le beeswarm, la couleur d'une variable catégorielle correspond à son code ordinal, ce qui n'a pas de sens métier. C'est pourquoi le notebook présente les contributions moyennes **par modalité**.

## 4. Explication locale

Exemple 1 : le vrai défaut le plus risqué du jeu de test, avec P(défaut) = **92.4 %**.

![waterfall](../reports/figures/shap_waterfall_risky.png)

Partant de la valeur de base E[f(x)] = −0.843 log-odds (≈ 30 %, le taux moyen), les contributions s'additionnent jusqu'à f(x) = +2.497 log-odds, soit 92.4 % :

- durée de 48 mois : +0.87 ;
- compte débiteur : +0.65 ;
- montant de 4 308 DM : +0.45 ;
- épargne inférieure à 100 DM : +0.30 ;
- locataire : +0.29.

La vérification d'additivité donne base + Σ SHAP = +2.4968 = logit(p) au 10⁻⁶ près. C'est la propriété d'*efficience* des valeurs de Shapley, testée automatiquement.

Exemple 2 : un bon payeur, avec P(défaut) = **0.6 %**. Les facteurs principaux sont `purpose = used car` (−1.15), `checking_status = no checking` (−1.08) et `credit_history = critical/other existing credit` (−0.50).

Pour l'exemple 1, l'API renvoie :

> Probabilité de défaut estimée : 92.4% (seuil de décision 13%, moyenne du portefeuille 30.1%) → risque élevé de défaut (dossier à refuser ou à revoir). Principaux facteurs : « Durée du crédit (mois) = 48 » augmente le risque (contribution SHAP +0.870) ; « Solde du compte courant = <0 » augmente le risque (contribution SHAP +0.651) ; « Montant du crédit = 4308 » augmente le risque (contribution SHAP +0.447).

## 5. Intégration MLOps

### 5.1 MLflow Tracking : ce que chaque run consigne

| Catégorie | Contenu |
|---|---|
| Paramètres | hyperparamètres XGBoost, seuil métier, tailles train/test |
| Dataset | `mlflow.log_input` (jeu d'entraînement, cible `default`) |
| Métriques | AUC CV/test, F1, rappel, Brier, coût métier, **erreur d'additivité SHAP**, **`shap_mean_abs.<variable>`** pour chacune des 20 variables (l'importance globale devient comparable d'un run à l'autre dans l'UI) |
| Artefacts `shap/` | beeswarm, bar, waterfalls (client risqué et client sûr), 3 graphiques de dépendance, `global_importance.csv`, exemples d'explications locales (JSON), **valeurs SHAP de référence** (parquet), utilisées ensuite par le monitoring |
| Artefacts `model_explanations_shap/` | `mlflow.shap.log_explanation(...)` : explication « en une ligne » via KernelExplainer, dans l'espace des probabilités |
| Tags | `explainer`, `shap_output_space`, `shap.top_features` |

Le KernelExplainer de MLflow est agnostique au modèle. Il sert de **contrôle croisé** : un test vérifie que son classement des importances concorde avec celui de TreeExplainer (Spearman > 0.7).

### 5.2 L'explainer est consigné avec le modèle (Registry)

Le modèle enregistré sous le nom `credit-risk-xai` est un **modèle pyfunc personnalisé** (`CreditRiskPyfunc`) qui contient trois artefacts : le pipeline (`pipeline.joblib`), le **TreeExplainer** (`explainer.joblib`) et les métadonnées (seuil, importances, métriques). Sa méthode `predict` retourne la probabilité, la décision et une colonne `shap__<variable>` par variable. **Une version du Registry fournit donc toujours ses propres explications.** Le modèle et l'explainer ne peuvent pas être désynchronisés.

> **Décision de conception.** Nous avons d'abord essayé `mlflow.shap.log_explainer`. Avec SHAP 0.51 et MLflow 3.18, l'enregistrement réussit mais le **rechargement échoue** pour un TreeExplainer (`ValueError: Unsupported encoder type found: None`), quelles que soient les options. L'encapsulation dans un pyfunc est plus robuste, et un seul URI (`models:/credit-risk-xai@champion`) suffit à l'API pour obtenir le modèle et l'explainer.

À l'enregistrement, `train.py` annote automatiquement la version du Registry :

- une **description** avec le tableau du top-5 SHAP ;
- des **tags** : `shap.top_features`, `shap.top1`, `shap.additivity_max_error`, `test_roc_auc`, `decision_threshold`, `validation_status` ;
- l'**alias `champion`**, attribué seulement si le *quality gate* est franchi (AUC ≥ 0.70 et additivité < 10⁻³).

![registry](../reports/screenshots/mlflow_registry_version.png)

### 5.3 API

L'API FastAPI (`app.py`) charge le modèle depuis `MODEL_URI` (Registry) ou depuis l'export local. Pydantic valide chaque entrée : les modalités sont contraintes par des types `Literal` et les valeurs numériques par des bornes. Chaque prédiction est **journalisée avec ses valeurs SHAP** (JSONL), ce qui alimente le monitoring. Le service est conteneurisé : le Dockerfile entraîne le modèle pendant le build, et l'image est autonome et non-root, avec un healthcheck.

## 6. Monitoring de la dérive des explications

### 6.1 Méthode

- **Référence** : les valeurs SHAP du jeu de test, consignées par `train.py`.
- **Production** : les valeurs SHAP journalisées par l'API.
- **PSI par variable** : classes = déciles de la référence, PSI = Σ (p_cur − p_ref) · ln(p_cur / p_ref). Seuils usuels : < 0.10 stable, 0.10 à 0.25 surveillance, ≥ 0.25 alerte.
- **Plancher de bruit** : sans aucune dérive, un PSI calculé sur des échantillons finis reste positif. Sous l'hypothèse nulle, PSI · N_eff suit approximativement un χ²(B−1), avec N_eff = N·M/(N+M). Une variable n'est signalée que si son PSI dépasse **aussi** le quantile à 99 % de ce bruit. Avec N = 200 et M = 400, ce plancher vaut 0.162.
- **Dérive de l'explication globale** : corrélation de Spearman entre les classements mean |SHAP| et recouvrement du top-5.
- **Evidently 0.7** : un rapport `DataDriftPreset(method="psi")` sur les colonnes SHAP et un rapport de dérive des données d'entrée.
- Chaque analyse crée un run dans l'expérience MLflow `credit-default-xai-monitoring`, avec un PSI par variable en métrique et les rapports HTML en artefacts.

`monitoring/simulate_production.py` envoie deux lots de 400 demandes à l'API réelle :

- **stable** : nouveaux clients tirés de la même population ;
- **drifted** : choc économique, avec davantage de comptes débiteurs et d'épargne faible, des crédits plus longs (+12 mois) et plus élevés (×1.8), une clientèle plus jeune et une part accrue de crédits « business ».

### 6.2 Résultats

| Scénario | Statut | PSI SHAP max | Variables en alerte | Spearman des importances | Top-5 conservé | P(défaut) moyenne | Part à haut risque |
|---|---|---|---|---|---|---|---|
| stable | **stable** | 0.144 | 0 | 0.998 | 5/5 | 30.6 % | 59.8 % |
| drifted | **alerte** | 0.751 | 6 | 0.991 | 4/5 | 47.8 % | 86.5 % |

![PSI SHAP](../reports/figures/shap_psi_by_scenario.png)

Scénario dérivé, variables les plus touchées :

| Variable | PSI SHAP | PSI entrée |
|---|---|---|
| `checking_status` | 0.751 | 0.774 |
| `savings_status` | 0.658 | 0.281 |
| `duration` | 0.433 | 0.304 |
| `other_parties` | **0.315** | **0.029** |
| `other_payment_plans` | **0.307** | **0.007** |
| `num_dependents` | **0.251** | **0.000** |
| `purpose` | **0.176** | **0.753** |

![distributions](../reports/figures/shap_distribution_drift.png)

### 6.3 Enseignements

1. **La dérive des explications n'est pas la dérive des données.** `other_parties`, `other_payment_plans` et `num_dependents` n'ont **pas changé en entrée** (PSI ≤ 0.03), mais leurs contributions SHAP dérivent fortement. Par interaction, quand la population compte plus de comptes débiteurs, le poids d'un garant ou d'autres plans de paiement change. Un monitoring limité aux entrées ne verrait pas que **le raisonnement du modèle sur la population servie a changé**.
2. **L'inverse est vrai aussi.** `purpose` dérive massivement en entrée (0.753), car 30 % des crédits deviennent « business », mais son explication bouge peu (0.176) : `business` a une contribution SHAP moyenne proche de 0. Une alerte basée sur les seules entrées serait ici un faux positif du point de vue décisionnel.
3. **L'explication globale reste lisible.** Spearman = 0.99 et top-3 inchangé : le modèle utilise toujours les mêmes leviers, mais `savings_status` entre dans le top-5. Avec 86.5 % de dossiers à haut risque, une revue métier et un réentraînement s'imposent.
4. **Le plancher de bruit compte.** Sans lui, le scénario stable aurait déclenché deux avertissements (`num_dependents` 0.144, `job` 0.135) dus au seul échantillonnage. Evidently, qui n'applique pas de correction de ce type, signale 6 colonnes SHAP sur 20 en dérive dans le scénario stable. Les deux approches sont complémentaires : Evidently pour la visualisation, le PSI corrigé pour décider d'une alerte.

## 7. XAI + GenAI

`credit_xai/genai.py` et l'endpoint `/explain/narrative` transmettent à un LLM (Claude, modèle `claude-opus-5-5`) **uniquement les faits calculés** : probabilité, seuil, base et top-3 SHAP avec leurs valeurs. Le LLM rédige 4 à 6 phrases pour un conseiller bancaire, en respectant trois garde-fous :

- consigne explicite de ne rien inventer ;
- interdiction de présenter une caractéristique protégée comme un levier d'amélioration ;
- **repli déterministe** sur un template si aucune clé n'est configurée, si le modèle décline la requête ou en cas d'erreur.

La réponse indique sa provenance (`narrative_source: "llm" | "template"`), ce qui garantit la traçabilité. La CI et les tests n'ont besoin d'aucun service externe. Le LLM sert d'**interface** à l'explication, sans s'y substituer : la justification de référence reste la décomposition SHAP, exacte et auditable.

## 8. Qualité logicielle et CI

- **36 tests pytest** :
  - additivité, déterminisme, indépendance au lot, tri et signe du top-3, signe attendu de `checking_status` ;
  - concordance TreeExplainer/KernelExplainer, égalité entre la sortie pyfunc et l'explainer ;
  - artefacts SHAP présents dans le run, tags et alias du Registry, chargement de `@champion` avec son explainer ;
  - API : validation 422, journalisation, `/monitoring/drift` ;
  - propriétés du PSI.
- **`scripts/validate_explanations.py`** : quality gate en 7 contrôles, dont la validation du détecteur de dérive (stable ⇒ pas d'alerte, dérivé ⇒ alerte).
- **GitHub Actions** : lint (ruff), tests, entraînement, simulation et monitoring, validation, publication des rapports, puis build Docker et smoke test de `/predict`.

## 9. Synthèse des décisions de conception

| Décision | Alternative écartée | Raison |
|---|---|---|
| Encodage ordinal | one-hot | une valeur SHAP par variable métier, explications lisibles |
| SHAP en log-odds | probabilité | additivité exacte de TreeExplainer ; la probabilité est fournie à côté |
| Seuil minimisant le coût (0.13) | 0.5 | matrice de coût 5:1 du dataset, choisi sur des prédictions *out-of-fold* |
| Pyfunc modèle + explainer | `mlflow.shap.log_explainer` | rechargement défaillant (SHAP 0.51) ; un seul URI pour l'API |
| Alias `champion` sous condition | promotion manuelle | quality gate automatique (AUC + additivité) |
| PSI avec plancher de bruit χ² | seuils fixes seuls | supprime les fausses alertes dues aux petits échantillons |
| Monitoring des SHAP **et** des entrées | entrées seules | détecte les changements de raisonnement par interaction (§6.3) |
| GenAI avec repli template | LLM obligatoire | CI reproductible, aucune dépendance externe, traçabilité de la source |
| pandas 2.3 | pandas 3 | Evidently n'est pas encore compatible avec pandas 3 |

## 10. Limites et perspectives

- Le dataset est petit (1 000 lignes) et ancien. Home Credit (300 000 lignes) permettrait une référence SHAP plus large, donc un plancher de bruit plus bas.
- La dérive simulée reste synthétique. En production, il faudrait du fenêtrage temporel (PSI glissant), une alerte automatique (webhook) et un réentraînement déclenché par le monitoring.
- L'équité n'est pas traitée en tant que telle : retrait ou contrôle de `personal_status` et `foreign_worker`, métriques de parité.
- SHAP TreeExplainer en mode *path-dependent* suppose les données d'entraînement comme référence implicite. Le mode *interventional* avec un jeu de fond explicite serait une variante à comparer.

## Références

1. Molnar, C. *Interpretable Machine Learning*. https://christophm.github.io/interpretable-ml-book
2. Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions*. NeurIPS.
3. MLflow Documentation : `mlflow.shap`. https://mlflow.org/docs/latest/python_api/mlflow.shap.html
4. Azure Databricks. *MLOps workflows*. Microsoft Learn.
5. *XAI Observability: Monitoring Explainability Drift in Production Models*. Zenodo (2026).
6. *Explaining explainability: A comprehensive survey on XAI*. ScienceDirect (2026).
7. *Inside the black box: A comprehensive survey of XAI benchmarks*. ScienceDirect (2026).
8. Hofmann, H. *Statlog (German Credit Data)*. UCI Machine Learning Repository.
