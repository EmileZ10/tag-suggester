"""Metadonnees des modeles (metadata.json) : schema, lecture, validation des entrees.

Un modele = un dossier `models/<name>/` contenant son fichier (model.joblib / model.onnx) et un `metadata.json`.
Le registre (registry.py) scanne ce dossier : ajouter un modele ne demande aucune ligne de code, seulement
deposer le dossier puis appeler POST /reload (ou redeployer).

Pourquoi un simple fichier JSON et pas un model registry externe (MLflow...) : pas de serveur ni de base de
donnees a heberger, les metadonnees sont versionnees dans git avec le modele, et on voit dans une PR ce qui change.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
MAX_TEXT = 5000
MAX_IMAGE_B64 = 8_000_000  # ~6 Mo d'image une fois decodee


class InputError(ValueError):
    """Entree de prediction invalide. `errors` est la liste des problemes, lisible par l'utilisateur."""

    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


class InputField(BaseModel):
    """Un champ du formulaire de prediction. Le Streamlit genere ses widgets a partir de cette description."""

    name: str
    type: Literal["text", "number", "integer", "category", "image"]
    label: str | None = None
    help: str | None = None
    required: bool = True
    values: list[str] | None = None  # valeurs possibles (type category)
    min: float | None = None
    max: float | None = None
    default: Any = None
    max_length: int | None = None

    @model_validator(mode="after")
    def _category_needs_values(self) -> InputField:
        if self.type == "category" and not self.values:
            raise ValueError(f"le champ '{self.name}' est de type category : 'values' est obligatoire")
        return self


class Param(BaseModel):
    """Un reglage de la prediction (seuil, nombre de resultats...). Optionnel, defini par le modele."""

    name: str
    type: Literal["number", "integer"]
    label: str | None = None
    help: str | None = None
    min: float
    max: float
    default: float
    step: float | None = None


class InputSchema(BaseModel):
    fields: list[InputField] = Field(min_length=1)


class TrainedOn(BaseModel):
    dataset: str
    date: str
    rows: int | None = None
    sha256: str | None = None


class Metadata(BaseModel):
    name: str
    version: str
    task: Literal["text_classification", "tabular", "image_classification"]
    framework: Literal["sklearn", "onnx"]
    description: str = ""
    input_schema: InputSchema
    parameters: list[Param] = []
    labels: list[str] = Field(min_length=2)
    multilabel: bool = False
    metrics: dict[str, float] = {}
    trained_on: TrainedOn
    model_file: str = "model.joblib"
    runtime: dict[str, Any] = {}  # reglages propres au predicteur (max_length, normalisation d'image...)
    quality_gate: dict[str, Any] = {}

    @field_validator("name")
    @classmethod
    def _valid_name(cls, v: str) -> str:
        if not NAME_RE.match(v):
            raise ValueError("name : minuscules, chiffres, '-' ou '_' uniquement (64 caracteres max)")
        return v

    @model_validator(mode="after")
    def _consistent(self) -> Metadata:
        names = [f.name for f in self.input_schema.fields]
        if len(set(names)) != len(names):
            raise ValueError("input_schema : noms de champs en double")
        if Path(self.model_file).name != self.model_file:
            raise ValueError("model_file doit etre un nom de fichier, sans dossier")
        return self


def read_metadata(directory: Path) -> Metadata:
    """Lit et valide `metadata.json`. Leve ValueError avec un message clair si le dossier est inutilisable."""
    path = directory / "metadata.json"
    if not path.exists():
        raise ValueError("metadata.json manquant")
    try:
        meta = Metadata.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except json.JSONDecodeError as e:
        raise ValueError(f"metadata.json illisible : {e}") from e
    except ValidationError as e:
        problems = "; ".join(f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors())
        raise ValueError(f"metadata.json invalide : {problems}") from e
    if meta.name != directory.name:
        raise ValueError(f"le nom '{meta.name}' doit etre celui du dossier '{directory.name}'")
    if not (directory / meta.model_file).exists():
        raise ValueError(f"fichier modele introuvable : {meta.model_file}")
    return meta


# ------------------------------------------------------------------ validation des entrees


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _check_range(label: str, value: float, lo: float | None, hi: float | None, errors: list[str]) -> None:
    if lo is not None and value < lo:
        errors.append(f"'{label}' doit etre >= {lo}")
    if hi is not None and value > hi:
        errors.append(f"'{label}' doit etre <= {hi}")


def validate_inputs(meta: Metadata, inputs: dict[str, Any]) -> dict[str, Any]:
    """Verifie une entree contre `input_schema`. Renvoie l'entree nettoyee ou leve InputError."""
    errors: list[str] = []
    clean: dict[str, Any] = {}
    known = {f.name for f in meta.input_schema.fields}
    errors += [f"champ inconnu : '{k}'" for k in inputs if k not in known]
    for f in meta.input_schema.fields:
        value = inputs.get(f.name)
        if value is None or (isinstance(value, str) and f.type != "image" and not value.strip()):
            if f.default is not None:
                clean[f.name] = f.default
            elif f.required:
                errors.append(f"champ obligatoire : '{f.name}'")
            continue
        if f.type == "text":
            if not isinstance(value, str):
                errors.append(f"'{f.name}' doit etre du texte")
            elif len(value) > (f.max_length or MAX_TEXT):
                errors.append(f"'{f.name}' est trop long (maximum {f.max_length or MAX_TEXT} caracteres)")
            else:
                clean[f.name] = value.strip()
        elif f.type in ("number", "integer"):
            if not _is_number(value) or (f.type == "integer" and int(value) != value):
                errors.append(f"'{f.name}' doit etre {'un entier' if f.type == 'integer' else 'un nombre'}")
            else:
                _check_range(f.name, value, f.min, f.max, errors)
                clean[f.name] = int(value) if f.type == "integer" else float(value)
        elif f.type == "category":
            if value not in (f.values or []):
                errors.append(f"'{f.name}' doit etre l'une de ces valeurs : {', '.join(f.values or [])}")
            else:
                clean[f.name] = value
        elif f.type == "image":
            if not isinstance(value, str) or not value:
                errors.append(f"'{f.name}' doit etre une image encodee en base64")
            elif len(value) > MAX_IMAGE_B64:
                errors.append(f"'{f.name}' est trop gros")
            else:
                clean[f.name] = value
    if errors:
        raise InputError(errors)
    return clean


def validate_params(meta: Metadata, params: dict[str, Any]) -> dict[str, float]:
    """Complete les reglages avec leurs valeurs par defaut et verifie les bornes."""
    errors: list[str] = []
    out: dict[str, float] = {p.name: p.default for p in meta.parameters}
    spec = {p.name: p for p in meta.parameters}
    for key, value in params.items():
        p = spec.get(key)
        if p is None:
            errors.append(f"reglage inconnu : '{key}'")
        elif not _is_number(value):
            errors.append(f"reglage '{key}' doit etre un nombre")
        else:
            _check_range(key, value, p.min, p.max, errors)
            out[key] = int(value) if p.type == "integer" else float(value)
    if errors:
        raise InputError(errors)
    return out
