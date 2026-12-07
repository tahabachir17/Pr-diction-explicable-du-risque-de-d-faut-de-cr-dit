# Image de service : l'API FastAPI avec un modèle entraîné et enregistré au build.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    PIP_NO_CACHE_DIR=1

# libgomp : runtime OpenMP requis par XGBoost
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY credit_xai/ credit_xai/
COPY monitoring/ monitoring/
COPY data/ data/
COPY train.py app.py ./

# Entraînement + SHAP + MLflow au build (dataset de 1 000 lignes : ~10 s).
# L'image contient ainsi le modèle, son explainer et la référence SHAP du monitoring.
RUN python train.py --skip-kernel-explanation

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
