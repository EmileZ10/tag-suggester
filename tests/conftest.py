"""Fixtures partagees : petits datasets synthetiques et vrais petits modeles entraines avec train.py."""
from __future__ import annotations

import random
from pathlib import Path

import pandas as pd
import pytest
import yaml

import train

TOPICS = {
    "python": ["python list comprehension", "pandas dataframe merge", "python dict sorting", "pip install error"],
    "javascript": ["javascript promise async", "react hook state", "node npm install", "jquery ajax call"],
    "java": ["java spring boot bean", "maven build failure", "java stream collect", "jvm heap memory"],
    "sql": ["sql join group by", "mysql index query", "postgres select count", "sql server stored procedure"],
}

TEXT_CONFIG = {
    "name": "mini_text",
    "task": "text_classification",
    "description": "petit modele de test",
    "inputs": [{"name": "title", "type": "text", "label": "Titre", "max_length": 200}],
    "target": "tag_name",
    "group_by": "post_id",
    "multilabel": True,
    "labels": {"max": 10, "min_count": 5},
    "model": {"type": "tfidf_logreg", "ngram_max": 2, "C": 10},
    "split": {"test_size": 0.2, "seed": 0},
    "quality_gate": {"metric": "f1_micro", "min": 0.3, "max_drop": 0.02},
}

TABULAR_CONFIG = {
    "name": "mini_tabular",
    "task": "tabular",
    "description": "petit modele tabulaire de test",
    "inputs": [
        {"name": "age", "type": "integer", "label": "Age"},
        {"name": "income", "type": "number", "label": "Revenu"},
        {"name": "city", "type": "category", "label": "Ville"},
    ],
    "target": "plan",
    "model": {"type": "random_forest", "n_estimators": 20},
    "split": {"test_size": 0.25, "seed": 0},
    "quality_gate": {"metric": "accuracy", "min": 0.6, "max_drop": 0.05},
}


def make_text_dataset(path: Path, posts_per_topic: int = 40, seed: int = 1) -> Path:
    rng = random.Random(seed)
    rows, pid = [], 0
    for tag, titles in TOPICS.items():
        for _ in range(posts_per_topic):
            pid += 1
            title = f"{rng.choice(titles)} {rng.choice(['help', 'question', 'how to', 'why does', 'example'])}"
            rows.append({"post_id": pid, "tag_name": tag, "tag_position": 0, "title": title})
            if rng.random() < 0.3:  # un second tag sur certaines questions (multi-label)
                rows.append({"post_id": pid, "tag_name": "database" if tag == "sql" else "programming", "tag_position": 1, "title": title})
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def make_tabular_dataset(path: Path, n: int = 240, seed: int = 2) -> Path:
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        income = rng.uniform(10, 100)
        rows.append({"age": rng.randint(18, 70), "income": round(income, 1), "city": rng.choice(["Lyon", "Paris", "Nice"]),
                     "plan": "premium" if income > 55 else "basic"})
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def write_config(path: Path, cfg: dict) -> Path:
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


@pytest.fixture(scope="session")
def workdir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("work")


@pytest.fixture(scope="session")
def text_dataset(workdir: Path) -> Path:
    return make_text_dataset(workdir / "text.csv")


@pytest.fixture(scope="session")
def tabular_dataset(workdir: Path) -> Path:
    return make_tabular_dataset(workdir / "tabular.csv")


@pytest.fixture(scope="session")
def models_dir(workdir: Path, text_dataset: Path, tabular_dataset: Path) -> Path:
    """Dossier models/ avec deux VRAIS petits modeles, produits par train.py (ce qui teste aussi l'entrainement)."""
    out = workdir / "models"
    train.run(text_dataset, write_config(workdir / "text.yaml", TEXT_CONFIG), out)
    train.run(tabular_dataset, write_config(workdir / "tabular.yaml", TABULAR_CONFIG), out)
    return out
