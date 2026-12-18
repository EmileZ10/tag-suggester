"""Entraine un modele a partir d'un dataset et d'une config, puis ecrit models/<name>/{model.joblib, metadata.json}.

    python train.py --dataset data/stackoverflow_posts.csv --config configs/stackoverflow_tags.yaml

Un nouveau dataset ne demande donc qu'une nouvelle config (colonnes, type de tache, modele), pas de nouveau code.
Taches gerees ici : `text_classification` (TF-IDF + regression logistique) et `tabular` (random forest / regression
logistique). Les modeles BERT/CV se fabriquent a part (export_onnx.py) : un fine-tuning dure trop longtemps pour un runner CI.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import MultiLabelBinarizer, OneHotEncoder, StandardScaler

TASKS = ("text_classification", "tabular")
DEFAULT_THRESHOLD = 0.3


class ConfigError(ValueError):
    """La config ou le dataset ne permettent pas d'entrainer. Message destine a l'utilisateur."""


# ------------------------------------------------------------------ config


def load_config(path: str | Path) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    for key in ("name", "task", "target", "inputs"):
        if key not in cfg:
            raise ConfigError(f"config : champ obligatoire manquant : '{key}'")
    if cfg["task"] not in TASKS:
        raise ConfigError(f"config : task doit etre l'une de {TASKS}")
    cfg.setdefault("model", {})
    cfg.setdefault("labels", {})
    cfg.setdefault("split", {})
    return cfg


def read_dataset(path: str | Path, cfg: dict[str, Any]) -> pd.DataFrame:
    df = pd.read_csv(path)
    needed = [f["name"] for f in cfg["inputs"]] + [cfg["target"]] + ([cfg["group_by"]] if cfg.get("group_by") else [])
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ConfigError(f"colonnes absentes du dataset : {', '.join(missing)} (colonnes presentes : {', '.join(df.columns)})")
    df = df.dropna(subset=needed)
    if len(df) < 50:
        raise ConfigError(f"dataset trop petit ({len(df)} lignes utilisables, minimum 50)")
    return df


# ------------------------------------------------------------------ texte


def _text_samples(df: pd.DataFrame, cfg: dict[str, Any]) -> tuple[list[str], list[list[str]]]:
    """Un exemple = (texte, liste de labels). Gere le format long (une ligne par label, regroupe par `group_by`)
    et les cellules a plusieurs labels separes par `separator`."""
    names = [f["name"] for f in cfg["inputs"]]
    target, multilabel = cfg["target"], cfg.get("multilabel", False)
    if cfg.get("group_by"):
        grouped = df.groupby(cfg["group_by"]).agg({**{n: "first" for n in names}, target: lambda s: list(dict.fromkeys(map(str, s)))})
        texts = grouped[names].astype(str).agg(" ".join, axis=1).tolist()
        labels = grouped[target].tolist()
    else:
        texts = df[names].astype(str).agg(" ".join, axis=1).tolist()
        sep = cfg.get("separator")
        labels = [[x.strip() for x in str(v).split(sep)] if sep else [str(v)] for v in df[target]]
    if not multilabel:
        labels = [lab[:1] for lab in labels]
    return texts, labels


def _keep_top_labels(labels: list[list[str]], cfg: dict[str, Any]) -> list[str]:
    counts = pd.Series([lab for row in labels for lab in row]).value_counts()
    min_count = int(cfg["labels"].get("min_count", 5))
    top = list(counts[counts >= min_count].head(int(cfg["labels"].get("max", 40))).index)
    if len(top) < 2:
        raise ConfigError(f"il faut au moins 2 labels presents {min_count} fois ou plus (trouves : {len(top)})")
    return top


def train_text(df: pd.DataFrame, cfg: dict[str, Any]) -> tuple[Pipeline, list[str], dict[str, float]]:
    multilabel = bool(cfg.get("multilabel", False))
    texts, raw_labels = _text_samples(df, cfg)
    top = _keep_top_labels(raw_labels, cfg)
    kept = [(t, [x for x in lab if x in top]) for t, lab in zip(texts, raw_labels)]
    kept = [(t, lab) for t, lab in kept if lab]
    X = [t for t, _ in kept]
    split = cfg["split"]
    seed, test_size = int(split.get("seed", 0)), float(split.get("test_size", 0.2))

    params = cfg["model"]
    tfidf = TfidfVectorizer(ngram_range=(1, int(params.get("ngram_max", 2))), sublinear_tf=True)
    clf = LogisticRegression(C=float(params.get("C", 10)), max_iter=1000)
    threshold = _threshold(cfg)

    if multilabel:
        Y = MultiLabelBinarizer(classes=top).fit_transform([lab for _, lab in kept])
        X_tr, X_te, Y_tr, Y_te = train_test_split(X, Y, test_size=test_size, random_state=seed)
        pos = Y_tr.sum(axis=0)
        keep = (pos > 0) & (pos < len(Y_tr))  # un label absent (ou present partout) du train ferait planter la regression
        if keep.sum() < 2:
            raise ConfigError("pas assez de labels exploitables apres la separation train/test")
        labels = [t for t, k in zip(top, keep) if k]
        Y_tr, Y_te = Y_tr[:, keep], Y_te[:, keep]
        tr, te = Y_tr.sum(axis=1) > 0, Y_te.sum(axis=1) > 0
        X_tr, Y_tr = [x for x, k in zip(X_tr, tr) if k], Y_tr[tr]
        X_te, Y_te = [x for x, k in zip(X_te, te) if k], Y_te[te]
        model = make_pipeline(tfidf, OneVsRestClassifier(clf))
        model.fit(X_tr, Y_tr)
        proba = model.predict_proba(X_te)
        metrics = {
            "f1_micro": f1_score(Y_te, proba > threshold, average="micro", zero_division=0),
            "f1_macro": f1_score(Y_te, proba > threshold, average="macro", zero_division=0),
            "precision_at_1": Y_te[np.arange(len(Y_te)), proba.argmax(axis=1)].mean(),
        }
    else:
        y = [lab[0] for _, lab in kept]
        counts = pd.Series(y).value_counts()
        stratify = y if counts.min() >= 2 and counts.size <= len(y) * test_size else None
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=stratify)
        model = make_pipeline(tfidf, clf)
        model.fit(X_tr, y_tr)
        labels = [str(c) for c in model.classes_]
        seen = [i for i, v in enumerate(y_te) if v in set(labels)]  # un label vu seulement dans le test ne se juge pas
        X_te, y_te = [X_te[i] for i in seen], [y_te[i] for i in seen]
        pred = model.predict(X_te)
        metrics = _classification_metrics(y_te, pred)
    metrics["train_size"], metrics["test_size"] = len(X_tr), len(X_te)
    return model, labels, {k: round(float(v), 4) for k, v in metrics.items()}


def _threshold(cfg: dict[str, Any]) -> float:
    for p in cfg.get("parameters", []):
        if p["name"] == "threshold":
            return float(p["default"])
    return DEFAULT_THRESHOLD


def _classification_metrics(y_true: Any, y_pred: Any) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


# ------------------------------------------------------------------ tabulaire


def train_tabular(df: pd.DataFrame, cfg: dict[str, Any]) -> tuple[Pipeline, list[str], dict[str, float]]:
    numeric = [f["name"] for f in cfg["inputs"] if f["type"] in ("number", "integer")]
    categorical = [f["name"] for f in cfg["inputs"] if f["type"] == "category"]
    if not numeric and not categorical:
        raise ConfigError("tabular : 'inputs' doit contenir des champs number, integer ou category")
    X = df[numeric + categorical]
    y = df[cfg["target"]].astype(str)
    split = cfg["split"]
    counts = y.value_counts()
    stratify = y if counts.min() >= 2 else None
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=float(split.get("test_size", 0.2)), random_state=int(split.get("seed", 0)), stratify=stratify
    )
    pre = ColumnTransformer(
        [
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")), categorical),
        ]
    )
    params = cfg["model"]
    kind = params.get("type", "random_forest")
    if kind == "random_forest":
        est = RandomForestClassifier(n_estimators=int(params.get("n_estimators", 200)), random_state=int(split.get("seed", 0)), n_jobs=1)
    elif kind == "logreg":
        est = LogisticRegression(C=float(params.get("C", 1.0)), max_iter=2000)
    else:
        raise ConfigError(f"tabular : model.type inconnu '{kind}' (random_forest ou logreg)")
    model = Pipeline([("prep", pre), ("clf", est)])
    model.fit(X_tr, y_tr)
    metrics = _classification_metrics(y_te, model.predict(X_te))
    metrics["train_size"], metrics["test_size"] = len(X_tr), len(X_te)
    return model, [str(c) for c in model.classes_], {k: round(float(v), 4) for k, v in metrics.items()}


# ------------------------------------------------------------------ metadata


def default_parameters(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    if cfg.get("parameters"):
        return cfg["parameters"]
    params = [{"name": "top_k", "type": "integer", "label": "Nombre de resultats", "min": 1, "max": 10, "default": 3}]
    if cfg.get("multilabel"):
        params.insert(0, {"name": "threshold", "type": "number", "label": "Seuil de confiance", "min": 0, "max": 1,
                          "default": DEFAULT_THRESHOLD, "step": 0.05,
                          "help": "Un label n'est propose que si le modele est sur a plus de ce niveau."})
    return params


def input_schema(df: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    """Decrit le formulaire. Valeurs possibles, bornes et defauts sont deduits des donnees ; la config peut les surcharger."""
    fields = []
    for raw in cfg["inputs"]:
        f = dict(raw)
        f.setdefault("label", f["name"])
        col = df[f["name"]]
        if f["type"] == "category":
            f.setdefault("values", sorted(col.astype(str).unique().tolist()))
            f.setdefault("default", f["values"][0])
        elif f["type"] in ("number", "integer"):
            f.setdefault("min", float(np.floor(col.min())))
            f.setdefault("max", float(np.ceil(col.max())))
            f.setdefault("default", float(col.median()) if f["type"] == "number" else int(col.median()))
        fields.append(f)
    return {"fields": fields}


def build_metadata(cfg: dict[str, Any], df: pd.DataFrame, labels: list[str], metrics: dict[str, float],
                   dataset: Path, version: str | None) -> dict[str, Any]:
    now = datetime.now(UTC)
    return {
        "name": cfg["name"],
        "version": version or cfg.get("version") or f"{now:%Y.%m.%d-%H%M}",
        "task": cfg["task"],
        "framework": "sklearn",
        "description": cfg.get("description", ""),
        "input_schema": input_schema(df, cfg),
        "parameters": default_parameters(cfg),
        "labels": labels,
        "multilabel": bool(cfg.get("multilabel", False)),
        "metrics": metrics,
        "trained_on": {
            "dataset": dataset.name,
            "date": now.isoformat(timespec="seconds"),
            "rows": int(len(df)),
            "sha256": hashlib.sha256(dataset.read_bytes()).hexdigest()[:16],
        },
        "model_file": "model.joblib",
        "quality_gate": cfg.get("quality_gate", {}),
    }


def run(dataset: Path, config: Path, output: Path, version: str | None = None) -> dict[str, Any]:
    cfg = load_config(config)
    df = read_dataset(dataset, cfg)
    trainer = train_text if cfg["task"] == "text_classification" else train_tabular
    model, labels, metrics = trainer(df, cfg)
    meta = build_metadata(cfg, df, labels, metrics, dataset, version)
    folder = output / cfg["name"]
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, folder / "model.joblib")
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, type=Path, help="CSV d'entrainement")
    parser.add_argument("--config", required=True, type=Path, help="YAML decrivant colonnes, tache et modele")
    parser.add_argument("--output", type=Path, default=Path("models"), help="dossier des modeles (defaut : models)")
    parser.add_argument("--version", help="version du modele (defaut : date de l'entrainement)")
    args = parser.parse_args()
    try:
        meta = run(args.dataset, args.config, args.output, args.version)
    except (ConfigError, FileNotFoundError, pd.errors.ParserError) as e:
        print(f"Erreur : {e}", file=sys.stderr)
        return 2
    print(f"Modele '{meta['name']}' v{meta['version']} ecrit dans {args.output / meta['name']}")
    for key, value in meta["metrics"].items():
        print(f"  {key}: {value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
