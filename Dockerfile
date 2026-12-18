FROM python:3.12-slim
WORKDIR /app

# onnxruntime + sklearn seulement (pas de torch) : image et RAM compatibles avec Render gratuit
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY api.py metadata.py predictors.py registry.py ./
# les modeles sont des donnees : en ajouter un = deposer un dossier dans models/ puis redeployer (ou POST /reload)
COPY models ./models

ENV PORT=8000 MODELS_DIR=models
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health', timeout=4)"
CMD ["sh", "-c", "uvicorn api:app --host 0.0.0.0 --port ${PORT}"]
