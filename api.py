"""API de suggestion de tags. Lancer : uvicorn api:app --reload  (docs : http://127.0.0.1:8000/docs)"""
import os
import secrets
import urllib.request
from contextlib import asynccontextmanager
from typing import Literal

import torch
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

import ml_pipeline as mp

BASE_DIR = "bert_base"  # config + tokenizer DistilBERT embarques dans le depot : aucun acces reseau au demarrage
THRESHOLD = 0.3
MAX_TAGS = 3
MAX_BATCH = 64
BERT_PATH = os.getenv("BERT_PATH", "model_bert_Emile_Zanna.pt")
BERT_URL = os.getenv("BERT_WEIGHTS_URL")  # optionnel : telecharge les poids au demarrage s'ils sont absents

models = {}
versions = {}  # version du modele ML actuellement servie


@asynccontextmanager
async def lifespan(app):
    # les modeles sont charges une seule fois au demarrage, pas a chaque requete
    try:
        ml, tags, version = mp.load_active()  # version en production, sinon le modele livre avec le depot
        models["ml"] = (ml, tags)
        versions["ml"] = version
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
    versions.clear()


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
    return {"status": "ok", "models_loaded": sorted(models), "ml_version": versions.get("ml")}


@app.post("/predict", response_model=Prediction)
def predict_single(q: Question):
    """Une seule question -> tags suggeres."""
    return _predict([q.title], q.model, q.threshold, q.max_tags)[0]


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(b: Batch):
    """Plusieurs questions en un appel (max 64)."""
    return _predict(b.titles, b.model, b.threshold, b.max_tags)


# ------------------------------------------------------------------ administration
# Deposer un jeu de donnees, entrainer, mettre en production. Reserve a celui qui connait ADMIN_TOKEN.

def require_admin(x_admin_token: str | None = Header(default=None)):
    expected = os.getenv("ADMIN_TOKEN")
    if not expected:
        # sans jeton configure sur le serveur, on refuse tout : sinon n'importe qui pourrait remplacer le modele
        raise HTTPException(403, "Administration desactivee : definir la variable ADMIN_TOKEN sur le serveur.")
    if not secrets.compare_digest((x_admin_token or "").encode(), expected.encode()):
        raise HTTPException(401, "Jeton d'administration invalide.")


admin = Depends(require_admin)


class TrainRequest(BaseModel):
    dataset_id: str


class FetchRequest(BaseModel):
    count: int = Field(300, ge=10, le=1000, description="nombre de questions a recuperer (le quota est de 300 requetes par jour)")


@app.post("/admin/datasets", dependencies=[admin])
async def upload_dataset(request: Request):
    """Depose un CSV (corps de la requete, colonnes post_id, title, tag_name). Il est valide puis sauvegarde."""
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > mp.MAX_BYTES:
        raise HTTPException(413, "Fichier trop gros.")
    try:
        return mp.save_dataset(await request.body())
    except ValueError as e:
        raise HTTPException(422, str(e))


@app.get("/admin/datasets", dependencies=[admin])
def list_datasets():
    return mp.list_datasets()


@app.post("/admin/train", dependencies=[admin])
def train(req: TrainRequest):
    """Lance l'entrainement d'un nouveau modele ML sur un jeu depose. Ne change pas la production."""
    try:
        started = mp.start_training(req.dataset_id)
    except (FileNotFoundError, ValueError):
        raise HTTPException(404, "Jeu de donnees inconnu.")
    if not started:
        raise HTTPException(409, "Un entrainement est deja en cours.")
    return mp.status()


@app.post("/admin/fetch", dependencies=[admin])
def fetch(req: FetchRequest):
    """Recupere de nouvelles questions via l'API Stack Exchange, les ajoute aux donnees existantes puis
    reentraine le modele ML sur l'ensemble. Ne change pas la production : on la change ensuite avec /activate."""
    if not mp.start_fetch_and_train(req.count):
        raise HTTPException(409, "Une tache est deja en cours.")
    return mp.status()


@app.get("/admin/fetch/info", dependencies=[admin])
def fetch_info():
    """Ce qui a deja ete recupere depuis Stack Overflow."""
    return mp.fetch_info()


@app.get("/admin/train/status", dependencies=[admin])
def train_status():
    return mp.status()


@app.get("/admin/models", dependencies=[admin])
def list_models():
    """Versions disponibles, avec leurs metriques, et celle qui est en production."""
    return {"active": versions.get("ml", mp.active_id()), "versions": mp.list_versions()}


@app.post("/admin/models/{version_id}/activate", dependencies=[admin])
def activate_model(version_id: str):
    """Met une version en production, sans redemarrage. Sert aussi de retour arriere."""
    try:
        model, tags = mp.load(version_id)  # on charge d'abord : si ca echoue, la production ne change pas
        mp.activate(version_id)
    except (FileNotFoundError, ValueError):
        raise HTTPException(404, "Version inconnue.")
    models["ml"] = (model, tags)
    versions["ml"] = version_id
    return {"active": version_id}