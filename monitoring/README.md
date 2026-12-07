# Monitoring de la dérive des explications

| Fichier | Rôle |
|---|---|
| `psi.py` | PSI (classes = déciles de la référence) avec plancher de bruit χ², PSI catégoriel, dérive de l'importance globale (Spearman, recouvrement du top-5). CLI : `python -m monitoring.psi --current monitoring/logs/predictions.jsonl` |
| `evidently_report.py` | Rapports Evidently : `DataDriftPreset(method="psi")` sur les colonnes SHAP, et dérive des variables d'entrée |
| `simulate_production.py` | Envoie deux lots de demandes à l'API (`stable`, `drifted`). L'API journalise elle-même entrées et SHAP dans `logs/` |
| `run_monitoring.py` | Analyse chaque scénario, produit les figures et les rapports dans `reports/`, et crée un run dans l'expérience MLflow `credit-default-xai-monitoring` |

```bash
python -m monitoring.simulate_production
python -m monitoring.run_monitoring            # option --fail-on-alert : code retour 1 en cas d'alerte
```

Exemple de sortie (commité) :

- [`reports/drift_report.md`](reports/drift_report.md) : rapport de dérive ;
- [`reports/drift_summary.json`](reports/drift_summary.json) : résultats détaillés ;
- `reports/evidently_*.html` : rapports Evidently, à ouvrir dans un navigateur.

En service, `GET /monitoring/drift` calcule le même rapport sur le journal de l'API (`logs/predictions.jsonl`).
