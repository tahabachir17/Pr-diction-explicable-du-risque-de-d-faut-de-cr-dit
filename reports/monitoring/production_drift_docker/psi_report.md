# Rapport de dérive des explications – production_drift

- Référence : 300 lignes — Courant : 500 lignes
- **Statut global : DRIFT**
- PSI SHAP max : 0.810
- PSI du score (probabilité) : 0.428 (drift)
- Corrélation de Spearman des rangs d'importance : 0.992
- Top-5 référence : checking_status, duration, savings_status, credit_amount, credit_history
- Top-5 courant : checking_status, duration, savings_status, credit_amount, credit_history

## PSI des valeurs SHAP

| Variable | PSI | Statut |
|---|---:|---|
| savings_status | 0.810 | drift |
| duration | 0.623 | drift |
| checking_status | 0.441 | drift |
| installment_commitment | 0.296 | drift |
| job | 0.283 | drift |
| other_parties | 0.276 | drift |
| own_telephone | 0.260 | drift |
| property_magnitude | 0.257 | drift |
| num_dependents | 0.168 | warning |
| other_payment_plans | 0.168 | warning |
| purpose | 0.147 | warning |
| housing | 0.084 | stable |
| employment | 0.081 | stable |
| residence_since | 0.073 | stable |
| credit_amount | 0.058 | stable |
| existing_credits | 0.043 | stable |
| age | 0.042 | stable |
| credit_history | 0.032 | stable |

## PSI des variables numériques

| Variable | PSI | Statut |
|---|---:|---|
| duration | 0.785 | drift |
| credit_amount | 0.577 | drift |
| installment_commitment | 0.092 | stable |
| age | 0.012 | stable |
| existing_credits | 0.001 | stable |
| residence_since | 0.000 | stable |
| num_dependents | 0.000 | stable |
