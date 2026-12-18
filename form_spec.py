"""Transforme `input_schema` / `parameters` (renvoyes par l'API) en description de widgets.

Fonctions pures, sans Streamlit : on peut les tester sans interface. app.py ne fait que les afficher.
Ajouter un type de champ = ajouter une branche ici (et son rendu dans app.py).
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Widget:
    name: str
    kind: str  # textarea | float | int | select | file
    label: str
    help: str | None = None
    required: bool = True
    options: tuple[str, ...] = ()
    min: float | None = None
    max: float | None = None
    default: Any = None
    step: float | None = None


_KINDS = {"text": "textarea", "number": "float", "integer": "int", "category": "select", "image": "file"}


def field_widgets(fields: list[dict[str, Any]]) -> list[Widget]:
    """Un widget par champ du schema d'entree."""
    widgets = []
    for f in fields:
        kind = _KINDS.get(f["type"])
        if kind is None:
            raise ValueError(f"type de champ non gere : {f['type']}")
        widgets.append(Widget(
            name=f["name"], kind=kind, label=f.get("label") or f["name"], help=f.get("help"),
            required=f.get("required", True), options=tuple(f.get("values") or ()),
            min=f.get("min"), max=f.get("max"), default=f.get("default"),
        ))
    return widgets


def param_widgets(params: list[dict[str, Any]]) -> list[Widget]:
    """Un widget par reglage de prediction (toujours numerique, avec bornes et valeur par defaut)."""
    return [
        Widget(name=p["name"], kind="int" if p["type"] == "integer" else "float", label=p.get("label") or p["name"],
               help=p.get("help"), min=p["min"], max=p["max"], default=p["default"], step=p.get("step"))
        for p in params
    ]


def encode_value(widget: Widget, raw: Any) -> Any:
    """Valeur du widget -> valeur JSON attendue par l'API. None si le champ est vide."""
    if raw is None or raw == "":
        return None
    if widget.kind == "file":
        return base64.b64encode(raw).decode("ascii")  # l'image voyage en base64 dans le JSON
    if widget.kind == "int":
        return int(raw)
    if widget.kind == "float":
        return float(raw)
    return raw


def build_payload(widgets: list[Widget], values: dict[str, Any]) -> dict[str, Any]:
    """Dictionnaire {champ: valeur} sans les champs vides."""
    encoded = {w.name: encode_value(w, values.get(w.name)) for w in widgets}
    return {k: v for k, v in encoded.items() if v is not None}


def missing_required(widgets: list[Widget], values: dict[str, Any]) -> list[str]:
    """Libelles des champs obligatoires encore vides (pour griser le bouton)."""
    return [w.label for w in widgets if w.required and w.default is None and encode_value(w, values.get(w.name)) is None]


def format_metric(value: float) -> str:
    """Les effectifs (taille du test...) s'affichent en entiers, les scores avec 3 decimales."""
    return str(int(value)) if float(value).is_integer() and abs(value) > 1 else f"{value:.3f}"
