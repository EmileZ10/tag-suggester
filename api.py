"""API generique : sert tous les modeles du dossier MODELS_DIR, decrits par leur metadata.json.

    uvicorn api:app --reload      (docs : http://127.0.0.1:8000/docs)

Variables d'environnement :
    MODELS_DIR     dossier des modeles                      (defaut : models)
    DEFAULT_MODEL  modele propose par defaut dans l'interface
    APP_ENV        dev | preprod | prod, affiche dans l'interface
    ADMIN_TOKEN    protege POST /reload (absent = route desactivee)

L'API est la seule source de verite : l'interface n'affiche que ce que renvoient ces routes.
"""
from __future__ import annotations

import logging
import os
import secrets
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from metadata import InputError, validate_inputs, validate_params
from predictors import InvalidInput
from registry import Registry

log = logging.getLogger("api")
MAX_BATCH = 64
STARTED = time.time()


def settings() -> dict[str, str | None]:
    """Lu a chaque appel : changer une variable d'environnement (puis redemarrer) suffit, pas de code a modifier."""
    return {
        "models_dir": os.getenv("MODELS_DIR", "models"),
        "default_model": os.getenv("DEFAULT_MODEL"),
        "env": os.getenv("APP_ENV", "dev"),
        # Render fournit RENDER_GIT_COMMIT : la CI s'en sert pour savoir quelle version est en ligne
        "commit": os.getenv("RENDER_GIT_COMMIT") or os.getenv("GIT_COMMIT"),
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.registry = Registry(settings()["models_dir"])  # type: ignore[arg-type]
    app.state.registry.reload()
    log.info("modeles charges : %s ; ignores : %s", app.state.registry.names(), app.state.registry.errors)
    yield


app = FastAPI(title="Model server", lifespan=lifespan)


def _registry() -> Registry:
    return app.state.registry


def _default_model(reg: Registry) -> str | None:
    wanted = settings()["default_model"]
    if wanted in reg.meta:
        return wanted
    return reg.names()[0] if reg.names() else None


def _rss_mb() -> float | None:
    """Memoire residente du processus (Linux uniquement : sert aux tests operationnels, RAM Render limitee)."""
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024, 1)
    except OSError:
        pass
    return None


def _get(name: str):
    reg = _registry()
    if name not in reg.meta:
        raise HTTPException(404, f"Modele inconnu : '{name}'. Disponibles : {', '.join(reg.names()) or 'aucun'}")
    return reg.meta[name], reg.predictors[name]


# ------------------------------------------------------------------ routes


@app.get("/health")
def health() -> dict[str, Any]:
    """Etat de l'API : environnement, version deployee, modeles charges (et ceux qui ont echoue)."""
    reg, cfg = _registry(), settings()
    default = _default_model(reg)
    return {
        "status": "ok" if reg.meta else "degraded",  # degraded = aucun modele utilisable
        "env": cfg["env"],
        "commit": cfg["commit"],
        "default_model": default,
        "models_loaded": reg.names(),
        "models_failed": reg.errors,
        "uptime_s": round(time.time() - STARTED),
        "memory_mb": _rss_mb(),
    }


@app.get("/models")
def list_models() -> dict[str, Any]:
    """Liste resumee des modeles disponibles."""
    reg = _registry()
    return {
        "default_model": _default_model(reg),
        "models": [
            {"name": m.name, "version": m.version, "task": m.task, "framework": m.framework,
             "description": m.description, "metrics": m.metrics}
            for m in (reg.meta[n] for n in reg.names())
        ],
    }


@app.get("/models/{name}")
def model_details(name: str) -> dict[str, Any]:
    """Metadonnees completes : schema d'entree, reglages, labels, metriques, dataset d'entrainement."""
    meta, _ = _get(name)
    return meta.model_dump(exclude={"model_file"})


class PredictRequest(BaseModel):
    inputs: dict[str, Any] = Field(examples=[{"title": "How to read a CSV file in Python?"}])
    params: dict[str, Any] = Field(default_factory=dict, examples=[{"threshold": 0.3, "top_k": 3}])


class BatchRequest(BaseModel):
    inputs: list[dict[str, Any]] = Field(min_length=1, max_length=MAX_BATCH)
    params: dict[str, Any] = Field(default_factory=dict)


def _run(name: str, inputs: list[dict[str, Any]], params: dict[str, Any]) -> dict[str, Any]:
    meta, predictor = _get(name)
    try:
        clean = [validate_inputs(meta, i) for i in inputs]
        settings_ = validate_params(meta, params)
        started = time.perf_counter()
        results = predictor.predict(clean, settings_)
    except (InputError, InvalidInput) as e:
        raise HTTPException(422, getattr(e, "errors", [str(e)])) from e
    return {
        "model": meta.name,
        "version": meta.version,
        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        "predictions": [{"labels": r} for r in results],
    }


@app.post("/models/{name}/predict")
def predict(name: str, req: PredictRequest) -> dict[str, Any]:
    """Une prediction. Le contenu de `inputs` est decrit par `input_schema` dans GET /models/{name}."""
    out = _run(name, [req.inputs], req.params)
    return {**out, "prediction": out["predictions"][0]["labels"]}


@app.post("/models/{name}/predict/batch")
def predict_batch(name: str, req: BatchRequest) -> dict[str, Any]:
    """Plusieurs predictions en un appel (64 maximum)."""
    return _run(name, req.inputs, req.params)


@app.post("/reload")
def reload_models(x_admin_token: str | None = Header(default=None)) -> dict[str, Any]:
    """Rescanne MODELS_DIR sans redemarrer : on depose un nouveau dossier de modele, on appelle /reload."""
    expected = os.getenv("ADMIN_TOKEN")
    if not expected:
        # sans jeton configure on refuse tout : sinon n'importe qui pourrait provoquer des rechargements
        raise HTTPException(403, "Rechargement desactive : definir ADMIN_TOKEN sur le serveur.")
    if not secrets.compare_digest((x_admin_token or "").encode(), expected.encode()):
        raise HTTPException(401, "Jeton invalide.")
    reg = _registry()
    reg.reload()
    return {"models_loaded": reg.names(), "models_failed": reg.errors}
