"""Entrainement du modele ML sur un CSV depose par l'utilisateur, et registre de versions.

Tout est stocke dans STORE_DIR (par defaut ./store) :
  datasets/<id>.csv + <id>.json      jeux de donnees deposes
  models/<id>/model.joblib + metrics.json   versions entrainees
  current.json                       version en production (absent = modele livre avec le depot)
"""
import io
import json
import os
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MultiLabelBinarizer

import stackexchange

STORE = Path(os.getenv("STORE_DIR", "store"))
BASELINE_FILE = Path(os.getenv("BASELINE_MODEL", "model_ml_Emile_Zanna.joblib"))
BASELINE_ID = "baseline"
BASE_DATASET = Path(os.getenv("BASE_DATASET", "stackoverflow_posts.csv"))  # donnees d'origine, reprises a chaque recuperation
REQUIRED_COLUMNS = ("post_id", "title", "tag_name")
MAX_BYTES = 20 * 1024 * 1024
N_TAGS = 40  # on garde les 40 tags les plus frequents, comme dans train_ml_Emile_Zanna.py
MIN_TAG_COUNT = 5  # un tag vu moins de 5 fois ne peut pas etre appris
MIN_POSTS = 100
THRESHOLD = 0.3
SPLIT_SEED = 0

_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _check_id(value):
    # empeche d'aller lire/ecrire hors du dossier de stockage (ex. "../../x")
    if not _ID.match(value or ""):
        raise ValueError("identifiant invalide")
    return value


def _now():
    return datetime.now(timezone.utc)


def _new_id():
    return f"{_now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"


def _atomic_write(path, text):
    # ecriture dans un fichier temporaire puis renommage : un arret en plein milieu ne corrompt rien
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


# ----------------------------------------------------------------- jeux de donnees

def read_csv(raw):
    """Valide un CSV depose et le renvoie en DataFrame. Leve ValueError avec un message lisible."""
    if not raw:
        raise ValueError("Le fichier est vide.")
    if len(raw) > MAX_BYTES:
        raise ValueError(f"Fichier trop gros ({len(raw) // 1024 // 1024} Mo, maximum {MAX_BYTES // 1024 // 1024} Mo).")
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as e:  # pandas leve plusieurs types d'erreurs selon le probleme
        raise ValueError(f"CSV illisible : {e}") from e
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes : {', '.join(missing)}. Colonnes attendues : {', '.join(REQUIRED_COLUMNS)}.")
    df = df.dropna(subset=list(REQUIRED_COLUMNS))
    df["tag_name"] = df["tag_name"].astype(str)
    if df.post_id.nunique() < MIN_POSTS:
        raise ValueError(f"Il faut au moins {MIN_POSTS} questions (le fichier en contient {df.post_id.nunique()}).")
    counts = df.tag_name.value_counts()
    if (counts >= MIN_TAG_COUNT).sum() < 2:
        raise ValueError(f"Il faut au moins 2 tags presents {MIN_TAG_COUNT} fois ou plus.")
    return df


def save_dataset(raw, source="upload"):
    """Valide puis enregistre un CSV. Renvoie ses metadonnees."""
    df = read_csv(raw)
    did = _new_id()
    folder = STORE / "datasets"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{did}.csv").write_bytes(raw)
    counts = df.tag_name.value_counts()
    meta = {
        "id": did,
        "source": source,
        "uploaded_at": _now().isoformat(timespec="seconds"),
        "size_bytes": len(raw),
        "rows": int(len(df)),
        "posts": int(df.post_id.nunique()),
        "tags": int(df.tag_name.nunique()),
        "usable_tags": int((counts >= MIN_TAG_COUNT).sum()),
    }
    _atomic_write(folder / f"{did}.json", json.dumps(meta))
    return meta


def list_datasets():
    folder = STORE / "datasets"
    if not folder.exists():
        return []
    metas = [json.loads(p.read_text(encoding="utf-8")) for p in folder.glob("*.json")]
    return sorted(metas, key=lambda m: m["id"], reverse=True)


# ----------------------------------------------------------------- recuperation Stack Overflow

def fetch_info():
    """Ce qui a deja ete recupere depuis Stack Overflow."""
    try:
        state = json.loads((STORE / "fetch_state.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        state = {}
    path = STORE / "fetched.csv"
    posts = int(pd.read_csv(path, usecols=["post_id"]).post_id.nunique()) if path.exists() else 0
    return {"last_creation_date": state.get("last_creation_date"), "fetched_posts": posts}


def fetch_and_merge(count):
    """Recupere de nouvelles questions via l'API Stack Exchange et les AJOUTE a tout ce qu'on a deja
    (donnees d'origine + recuperations precedentes). Enregistre le tout comme un nouveau jeu de donnees.
    Renvoie (meta du jeu, nombre de nouvelles questions)."""
    after = fetch_info()["last_creation_date"]
    questions, newest = stackexchange.fetch_questions(count, after)
    if not questions:
        raise ValueError("Aucune nouvelle question depuis la derniere recuperation.")
    new_rows = pd.DataFrame(
        [{"post_id": q["post_id"], "tag_name": tag, "tag_position": i, "title": q["title"]}
         for q in questions for i, tag in enumerate(q["tags"])]
    )
    fetched_path = STORE / "fetched.csv"
    parts = [pd.read_csv(fetched_path)] if fetched_path.exists() else []
    fetched = pd.concat(parts + [new_rows]).drop_duplicates(["post_id", "tag_name"])
    fetched_path.parent.mkdir(parents=True, exist_ok=True)
    fetched.to_csv(str(fetched_path) + ".tmp", index=False)
    os.replace(str(fetched_path) + ".tmp", fetched_path)

    base = [pd.read_csv(BASE_DATASET)] if BASE_DATASET.exists() else []
    columns = ["post_id", "tag_name", "tag_position", "title"]
    combined = pd.concat([b[columns] for b in base] + [fetched[columns]]).drop_duplicates(["post_id", "tag_name"])
    meta = save_dataset(combined.to_csv(index=False).encode("utf-8"), source="stackexchange")
    _atomic_write(STORE / "fetch_state.json", json.dumps({"last_creation_date": newest}))  # seulement si tout a reussi
    return meta, len(questions)


# ----------------------------------------------------------------- entrainement

def train(dataset_id):
    """Entraine TF-IDF + regression logistique (memes hyperparametres que le modele livre)
    et enregistre une nouvelle version avec ses metriques. Ne la met PAS en production."""
    path = STORE / "datasets" / f"{_check_id(dataset_id)}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Jeu de donnees inconnu : {dataset_id}")
    df = read_csv(path.read_bytes())

    counts = df.tag_name.value_counts()
    top = list(counts[counts >= MIN_TAG_COUNT].head(N_TAGS).index)
    df = df[df.tag_name.isin(top)]
    posts = df.groupby("post_id").agg(title=("title", "first"), tags=("tag_name", lambda s: list(dict.fromkeys(s))))
    mlb = MultiLabelBinarizer(classes=top)
    Y = mlb.fit_transform(posts.tags)
    X_train, X_test, Y_train, Y_test = train_test_split(posts.title.tolist(), Y, test_size=0.2, random_state=SPLIT_SEED)

    # un tag absent (ou present partout) du train ferait planter la regression logistique : on l'ecarte
    pos = Y_train.sum(axis=0)
    keep = (pos > 0) & (pos < len(Y_train))
    if keep.sum() < 2:
        raise ValueError("Pas assez de tags exploitables apres la separation train/test.")
    tags = [t for t, k in zip(top, keep) if k]
    Y_train, Y_test = Y_train[:, keep], Y_test[:, keep]
    tr, te = Y_train.sum(axis=1) > 0, Y_test.sum(axis=1) > 0
    X_train, Y_train = [x for x, k in zip(X_train, tr) if k], Y_train[tr]
    X_test, Y_test = [x for x, k in zip(X_test, te) if k], Y_test[te]

    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        OneVsRestClassifier(LogisticRegression(C=10, max_iter=1000)),
    )
    model.fit(X_train, Y_train)
    probs = model.predict_proba(X_test)

    version = _new_id()
    metrics = {
        "id": version,
        "dataset_id": dataset_id,
        "trained_at": _now().isoformat(timespec="seconds"),
        "posts": int(len(posts)),
        "n_tags": len(tags),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "threshold": THRESHOLD,
        "f1_micro": round(float(f1_score(Y_test, probs > THRESHOLD, average="micro", zero_division=0)), 4),
        "precision_at_1": round(float(Y_test[np.arange(len(Y_test)), probs.argmax(axis=1)].mean()), 4),
        "sklearn_version": sklearn.__version__,  # un modele pickle ne se relit bien qu'avec la meme version
    }
    folder = STORE / "models" / version
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump((model, tags), folder / "model.joblib")
    _atomic_write(folder / "metrics.json", json.dumps(metrics))
    return metrics


# ----------------------------------------------------------------- registre / production

def baseline_entry():
    return {"id": BASELINE_ID, "trained_at": None, "dataset_id": None, "f1_micro": 0.52, "precision_at_1": 0.57,
            "note": "modele livre avec le depot (chiffres du README)"}


def list_versions():
    folder = STORE / "models"
    versions = []
    if folder.exists():
        versions = [json.loads(p.read_text(encoding="utf-8")) for p in folder.glob("*/metrics.json")]
    versions.sort(key=lambda m: m["id"], reverse=True)
    return versions + [baseline_entry()]


def active_id():
    try:
        vid = json.loads((STORE / "current.json").read_text(encoding="utf-8"))["version"]
    except (FileNotFoundError, ValueError, KeyError):
        return BASELINE_ID
    if vid != BASELINE_ID and not (STORE / "models" / vid / "model.joblib").exists():
        return BASELINE_ID  # version supprimee (ex. disque efface au redemarrage) : retour au modele livre
    return vid


def load(version_id):
    """Charge une version. Renvoie (pipeline, liste_de_tags)."""
    if version_id == BASELINE_ID:
        model, tags = joblib.load(BASELINE_FILE)
    else:
        path = STORE / "models" / _check_id(version_id) / "model.joblib"
        if not path.exists():
            raise FileNotFoundError(f"Version inconnue : {version_id}")
        model, tags = joblib.load(path)
    return model, list(tags)


def load_active():
    vid = active_id()
    model, tags = load(vid)
    return model, tags, vid


def activate(version_id):
    """Met une version en production (ou revient en arriere : meme operation)."""
    if version_id != BASELINE_ID and not (STORE / "models" / _check_id(version_id) / "model.joblib").exists():
        raise FileNotFoundError(f"Version inconnue : {version_id}")
    _atomic_write(STORE / "current.json", json.dumps({"version": version_id, "activated_at": _now().isoformat(timespec="seconds")}))


# ----------------------------------------------------------------- entrainement en arriere-plan

_lock = threading.Lock()
_job = {"state": "idle"}


def _launch(target, args, **initial):
    with _lock:
        if _job["state"] == "running":
            return False
        _job.clear()
        _job.update(state="running", started_at=_now().isoformat(timespec="seconds"), **initial)
    threading.Thread(target=target, args=args, daemon=True).start()
    return True


def _finish(**update):
    with _lock:
        _job.update(update, finished_at=_now().isoformat(timespec="seconds"))


def start_training(dataset_id):
    """Lance l'entrainement dans un thread. Renvoie False si une tache est deja en cours."""
    if not (STORE / "datasets" / f"{_check_id(dataset_id)}.csv").exists():
        raise FileNotFoundError(f"Jeu de donnees inconnu : {dataset_id}")
    return _launch(_run_train, (dataset_id,), phase="train", dataset_id=dataset_id)


def start_fetch_and_train(count):
    """Recupere de nouvelles questions sur Stack Overflow puis REENTRAINE le modele sur toutes les donnees."""
    return _launch(_run_fetch, (count,), phase="fetch")


def _run_train(dataset_id):
    try:
        _finish(state="done", result=train(dataset_id))
    except Exception as e:  # on remonte n'importe quelle erreur d'entrainement a l'utilisateur
        _finish(state="failed", error=str(e))


def _run_fetch(count):
    try:
        meta, n_new = fetch_and_merge(count)
        with _lock:
            _job.update(phase="train", dataset_id=meta["id"], fetched=n_new)
        _finish(state="done", result=train(meta["id"]))
    except Exception as e:
        _finish(state="failed", error=str(e))

def status():
    with _lock:
        return dict(_job)
