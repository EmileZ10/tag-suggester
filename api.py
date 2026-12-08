"""API de suggestion de tags. Lancer : uvicorn api:app --reload  (docs : http://127.0.0.1:8000/docs)"""
from contextlib import asynccontextmanager
from typing import Literal

import joblib
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer

NAME = "distilbert-base-uncased"
THRESHOLD = 0.3
MAX_TAGS = 3
MAX_BATCH = 64

models = {}


@asynccontextmanager
async def lifespan(app):
    # les modeles sont charges une seule fois au demarrage, pas a chaque requete
    try:
        ml, tags = joblib.load("model_ml_Emile_Zanna.joblib")
        models["ml"] = (ml, list(tags))
    except FileNotFoundError:
        print("Modele ML absent : lancer train_ml_Emile_Zanna.py")
    try:
        saved = torch.load("model_bert_Emile_Zanna.pt", map_location="cpu", weights_only=True)
        bert = AutoModelForSequenceClassification.from_pretrained(NAME, num_labels=len(saved["tags"]))
        bert.load_state_dict(saved["state_dict"])
        bert.eval()
        models["bert"] = (bert, AutoTokenizer.from_pretrained(NAME), saved["tags"])
    except FileNotFoundError:
        print("Modele BERT absent : lancer train_bert_Emile_Zanna.py")
    yield
    models.clear()


app = FastAPI(title="Stack Overflow tag suggester", lifespan=lifespan)


class Question(BaseModel):
    title: str = Field(min_length=1, examples=["How to read a CSV file in Python?"])
    model: Literal["ml", "bert"] = "bert"


class Batch(BaseModel):
    titles: list[str] = Field(min_length=1, max_length=MAX_BATCH)
    model: Literal["ml", "bert"] = "bert"


class Prediction(BaseModel):
    title: str
    tags: list[str]
    probabilities: list[float]


def _pick(probs, tags):
    order = probs.argsort()[::-1][:MAX_TAGS]
    keep = [j for j in order if probs[j] > THRESHOLD] or [order[0]]  # au moins un tag
    return [tags[j] for j in keep], [round(float(probs[j]), 3) for j in keep]


def _predict(titles, which):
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
        t, p = _pick(probs, tags)
        out.append(Prediction(title=title, tags=t, probabilities=p))
    return out


@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": sorted(models)}


@app.post("/predict", response_model=Prediction)
def predict_single(q: Question):
    """Une seule question -> tags suggeres."""
    return _predict([q.title], q.model)[0]


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(b: Batch):
    """Plusieurs questions en un appel (max 64)."""
    return _predict(b.titles, b.model)
