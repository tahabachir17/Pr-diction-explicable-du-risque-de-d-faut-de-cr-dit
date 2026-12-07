# Rapport de dérive des explications – production_drift

- Référence : 300 lignes — Courant : 500 lignes
- **Statut global : DRIFT**
- PSI SHAP max : 0.819
- PSI du score (probabilité) : 0.463 (drift)
- Corrélation de Spearman des rangs d'importance : 0.981
- Top-5 référence : checking_status, duration, savings_status, credit_amount, credit_history
- Top-5 courant : checking_status, duration, credit_amount, savings_status, credit_history

## PSI des valeurs SHAP

| Variable | PSI | Statut |
|---|---:|---|
| savings_status | 0.819 | drift |
| duration | 0.597 | drift |
| num_dependents | 0.431 | drift |
| checking_status | 0.431 | drift |
| own_telephone | 0.350 | drift |
| installment_commitment | 0.318 | drift |
| other_parties | 0.301 | drift |
| job | 0.168 | warning |
| existing_credits | 0.163 | warning |
| other_payment_plans | 0.162 | warning |
| credit_amount | 0.159 | warning |
| property_magnitude | 0.157 | warning |
| purpose | 0.129 | warning |
| residence_since | 0.087 | stable |
| employment | 0.082 | stable |
| housing | 0.077 | stable |
| credit_history | 0.047 | stable |
| age | 0.026 | stable |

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
