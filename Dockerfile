FROM python:3.12-slim
WORKDIR /app

# torch CPU uniquement (image ~1 Go plus legere que la version CUDA)
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt --extra-index-url https://download.pytorch.org/whl/cpu

COPY api.py .
COPY bert_base ./bert_base
COPY model_ml_Emile_Zanna.joblib .
# les poids BERT (255 Mo) ne sont pas dans git : fournis-les par BERT_WEIGHTS_URL ou monte le fichier

ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "uvicorn api:app --host 0.0.0.0 --port ${PORT}"]