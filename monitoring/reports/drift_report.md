# Rapport de monitoring – dérive des explications SHAP

Référence : valeurs SHAP du jeu de test consignées à l'entraînement. Seuils PSI : < 0.10 stable, 0.10–0.25 surveillance, ≥ 0.25 alerte.

| Scénario | n | Statut | PSI SHAP max | Variables en alerte | Spearman importances | Recouvrement top-5 | P(défaut) moyenne | Part haut risque | Evidently : colonnes SHAP en dérive |
|---|---|---|---|---|---|---|---|---|---|
| stable | 400 | **stable** | 0.144 | 0 | 0.998 | 100% | 30.6% | 59.8% | 6/20 |
| drifted | 400 | **alert** | 0.751 | 6 | 0.991 | 80% | 47.8% | 86.5% | 16/20 |

## Scénario « stable »

| Variable | PSI SHAP | Seuil de bruit (χ² 99 %) | Statut | PSI entrée |
|---|---|---|---|---|
| `num_dependents` | 0.144 | 0.162 | stable | 0.000 |
| `job` | 0.135 | 0.162 | stable | 0.024 |
| `checking_status` | 0.099 | 0.162 | stable | 0.007 |
| `credit_amount` | 0.093 | 0.162 | stable | 0.065 |
| `credit_history` | 0.090 | 0.162 | stable | 0.015 |
| `foreign_worker` | 0.077 | 0.162 | stable | 0.000 |
| `savings_status` | 0.076 | 0.162 | stable | 0.053 |
| `installment_commitment` | 0.075 | 0.162 | stable | 0.024 |
| `other_parties` | 0.070 | 0.162 | stable | 0.009 |
| `employment` | 0.065 | 0.162 | stable | 0.084 |

Top-5 référence : checking_status, duration, credit_amount, purpose, credit_history  
Top-5 production : checking_status, duration, credit_amount, purpose, credit_history

Rapports Evidently : [`monitoring/reports/evidently_shap_drift_stable.html`](evidently_shap_drift_stable.html), [`monitoring/reports/evidently_data_drift_stable.html`](evidently_data_drift_stable.html)

## Scénario « drifted »

| Variable | PSI SHAP | Seuil de bruit (χ² 99 %) | Statut | PSI entrée |
|---|---|---|---|---|
| `checking_status` | 0.751 | 0.162 | alert | 0.774 |
| `savings_status` | 0.658 | 0.162 | alert | 0.281 |
| `duration` | 0.433 | 0.162 | alert | 0.304 |
| `other_parties` | 0.315 | 0.162 | alert | 0.029 |
| `other_payment_plans` | 0.307 | 0.162 | alert | 0.007 |
| `num_dependents` | 0.251 | 0.162 | alert | 0.000 |
| `job` | 0.197 | 0.162 | warning | 0.005 |
| `residence_since` | 0.190 | 0.162 | warning | 0.033 |
| `purpose` | 0.176 | 0.162 | warning | 0.753 |
| `own_telephone` | 0.172 | 0.162 | warning | 0.004 |

Top-5 référence : checking_status, duration, credit_amount, purpose, credit_history  
Top-5 production : checking_status, duration, credit_amount, credit_history, savings_status

Rapports Evidently : [`monitoring/reports/evidently_shap_drift_drifted.html`](evidently_shap_drift_drifted.html), [`monitoring/reports/evidently_data_drift_drifted.html`](evidently_data_drift_drifted.html)
