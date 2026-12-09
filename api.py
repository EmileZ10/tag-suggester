"""API de suggestion de tags. Lancer : uvicorn api:app --reload  (docs : http://127.0.0.1:8000/docs)"""
import os
import urllib.request
from contextlib import asynccontextmanager
from typing import Literal

import joblib
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

BASE_DIR = "bert_base"  # config + tokenizer DistilBERT embarques dans le depot : aucun acces reseau au demarrage
THRESHOLD = 0.3
MAX_TAGS = 3
MAX_BATCH = 64
BERT_PATH = os.getenv("BERT_PATH", "model_bert_Emile_Zanna.pt")
BERT_URL = os.getenv("BERT_WEIGHTS_URL")  # optionnel : telecharge les poids au demarrage s'ils sont absents

models = {}


@asynccontextmanager
async def lifespan(app):
    # les modeles sont charges une seule fois au demarrage, pas a chaque requete
    try:
        ml, tags = joblib.load("model_ml_Emile_Zanna.joblib")
        models["ml"] = (ml, list(tags))
    except FileNotFoundError:
        print("Modele ML absent : lancer train_ml_Emile_Zanna.py")
    if BERT_URL and not os.path.exists(BERT_PATH):
        print("Telechargement des poids BERT...")
        urllib.request.urlretrieve(BERT_URL, BERT_PATH)
    try:
        saved = torch.load(BERT_PATH, map_location="cpu", weights_only=True)
        config = AutoConfig.from_pretrained(BASE_DIR, num_labels=len(saved["tags"]), problem_type="multi_label_classification")
        bert = AutoModelForSequenceClassification.from_config(config)
        bert.load_state_dict(saved["state_dict"])
        bert.eval()
        models["bert"] = (bert, AutoTokenizer.from_pretrained(BASE_DIR), saved["tags"])
    except FileNotFoundError:
        print("Modele BERT absent : lancer train_bert_Emile_Zanna.py")
    yield
    models.clear()


app = FastAPI(title="Stack Overflow tag suggester", lifespan=lifespan)


class Params(BaseModel):
    model: Literal["ml", "bert"] = "bert"
    threshold: float = Field(THRESHOLD, ge=0, le=1, description="proba minimale pour garder un tag")
    max_tags: int = Field(MAX_TAGS, ge=1, le=10, description="nombre maximum de tags renvoyes")


class Question(Params):
    title: str = Field(min_length=1, max_length=500, examples=["How to read a CSV file in Python?"])


class Batch(Params):
    titles: list[str] = Field(min_length=1, max_length=MAX_BATCH)


class Prediction(BaseModel):
    title: str
    tags: list[str]
    probabilities: list[float]


def _pick(probs, tags, threshold, max_tags):
    order = probs.argsort()[::-1][:max_tags]
    keep = [j for j in order if probs[j] > threshold] or [order[0]]  # au moins un tag
    return [tags[j] for j in keep], [round(float(probs[j]), 3) for j in keep]


def _predict(titles, which, threshold, max_tags):
    if which not in models:
        raise HTTPException(503, f"Modele '{which}' non charge")
    if which == "ml":
        ml, tags = models["ml"]
        all_probs = ml.predict_proba(titles)
    else:
        bert, tok, tags = models["bert"]
        with torch.no_grad():
            enc = tok(titles, padding=True, truncation=True, max_length=48, return_tensors="pt")
            all_probs = torch.sigmoid(bert(**enc).logits).numpy()
    out = []
    for title, probs in zip(titles, all_probs):
        t, p = _pick(probs, tags, threshold, max_tags)
        out.append(Prediction(title=title, tags=t, probabilities=p))
    return out


@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": sorted(models), "tags": sorted(models[next(iter(models))][-1]) if models else []}


@app.post("/predict", response_model=Prediction)
def predict_single(q: Question):
    """Une seule question -> tags suggeres."""
    return _predict([q.title], q.model, q.threshold, q.max_tags)[0]


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(b: Batch):
    """Plusieurs questions en un appel (max 64)."""
    return _predict(b.titles, b.model, b.threshold, b.max_tags)
