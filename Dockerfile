FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY credit_xai/ credit_xai/
COPY monitoring/ monitoring/
COPY data/ data/
COPY train.py app.py ./

# Le modèle est entraîné à la construction de l'image : l'image est autonome et
# reproductible (données versionnées, graine fixée). En production, on préférera
# MODEL_URI=models:/credit-risk-xai@champion pointant vers un serveur MLflow.
RUN python train.py --skip-native-shap

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
