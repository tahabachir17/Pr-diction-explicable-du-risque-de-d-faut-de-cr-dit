# Rapport de dérive des explications – production_stable

- Référence : 300 lignes — Courant : 500 lignes
- **Statut global : STABLE**
- PSI SHAP max : 0.038
- PSI du score (probabilité) : 0.010 (stable)
- Corrélation de Spearman des rangs d'importance : 0.998
- Top-5 référence : checking_status, duration, savings_status, credit_amount, credit_history
- Top-5 courant : checking_status, duration, savings_status, credit_amount, employment

## PSI des valeurs SHAP

| Variable | PSI | Statut |
|---|---:|---|
| duration | 0.038 | stable |
| credit_history | 0.030 | stable |
| existing_credits | 0.027 | stable |
| property_magnitude | 0.024 | stable |
| employment | 0.023 | stable |
| credit_amount | 0.022 | stable |
| other_parties | 0.018 | stable |
| own_telephone | 0.016 | stable |
| num_dependents | 0.014 | stable |
| residence_since | 0.013 | stable |
| purpose | 0.013 | stable |
| savings_status | 0.011 | stable |
| other_payment_plans | 0.010 | stable |
| checking_status | 0.010 | stable |
| housing | 0.009 | stable |
| job | 0.007 | stable |
| installment_commitment | 0.007 | stable |
| age | 0.005 | stable |

## PSI des variables numériques

| Variable | PSI | Statut |
|---|---:|---|
| duration | 0.014 | stable |
| age | 0.012 | stable |
| credit_amount | 0.011 | stable |
| installment_commitment | 0.003 | stable |
| existing_credits | 0.001 | stable |
| residence_since | 0.000 | stable |
| num_dependents | 0.000 | stable |
