"""Predicteurs : une classe par couple (task, framework), choisie automatiquement depuis metadata.json.

Ajouter un nouveau TYPE de modele = ajouter une classe ici avec @register(task, framework).
Ajouter un modele d'un type deja gere = deposer un dossier dans models/, rien a coder.

Les bibliotheques lourdes (sklearn, onnxruntime, PIL) sont importees dans load() : l'API ne paie que ce qu'elle utilise.
"""
from __future__ import annotations

import base64
import binascii
import io
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

from metadata import Metadata

Score = dict[str, Any]  # {"label": str, "score": float}


class InvalidInput(ValueError):
    """L'entree est bien formee mais inutilisable (ex. image illisible). L'API la renvoie en 422."""


class UnsupportedModel(ValueError):
    """Aucun predicteur pour ce couple (task, framework)."""


def select_scores(scores: np.ndarray, labels: list[str], params: dict[str, float]) -> list[Score]:
    """Garde les `top_k` meilleurs labels dont le score depasse `threshold` (au moins un)."""
    top_k = int(params.get("top_k", 3))
    threshold = float(params.get("threshold", 0.0))
    order = np.argsort(scores)[::-1][:top_k]
    keep = [j for j in order if scores[j] > threshold] or [order[0]]
    return [{"label": labels[j], "score": round(float(scores[j]), 4)} for j in keep]


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


class BasePredictor(ABC):
    """Interface commune. `load()` lit le modele une fois ; `predict()` traite un lot d'entrees deja validees."""

    def __init__(self, meta: Metadata, directory: Path):
        self.meta = meta
        self.directory = directory
        self.path = directory / meta.model_file

    @abstractmethod
    def load(self) -> None: ...

    @abstractmethod
    def predict(self, inputs: list[dict[str, Any]], params: dict[str, float]) -> list[list[Score]]:
        """Un resultat par entree : liste de {"label", "score"} triee par score decroissant."""

    def _field_names(self, *types: str) -> list[str]:
        return [f.name for f in self.meta.input_schema.fields if f.type in types]


_REGISTRY: dict[tuple[str, str], type[BasePredictor]] = {}


def register(task: str, framework: str):
    def wrap(cls: type[BasePredictor]) -> type[BasePredictor]:
        _REGISTRY[(task, framework)] = cls
        return cls

    return wrap


def create_predictor(meta: Metadata, directory: Path) -> BasePredictor:
    """Factory : choisit la classe grace a task + framework (lus dans metadata.json)."""
    cls = _REGISTRY.get((meta.task, meta.framework))
    if cls is None:
        known = ", ".join(f"{t}/{f}" for t, f in sorted(_REGISTRY))
        raise UnsupportedModel(f"pas de predicteur pour {meta.task}/{meta.framework} (disponibles : {known})")
    return cls(meta, directory)


# ------------------------------------------------------------------ sklearn


class _SklearnPredictor(BasePredictor):
    def load(self) -> None:
        import joblib

        self.model = joblib.load(self.path)
        self.labels = self.meta.labels

    def _proba(self, x: Any) -> np.ndarray:
        proba = np.asarray(self.model.predict_proba(x))
        if proba.shape[1] != len(self.labels):
            raise ValueError("le nombre de labels de metadata.json ne correspond pas au modele")
        return proba

    def _rank(self, proba: np.ndarray, params: dict[str, float]) -> list[list[Score]]:
        return [select_scores(row, self.labels, params) for row in proba]


@register("text_classification", "sklearn")
class SklearnTextPredictor(_SklearnPredictor):
    """Pipeline sklearn (TF-IDF + classifieur) : prend le texte brut."""

    def predict(self, inputs, params):
        names = self._field_names("text")
        texts = [" ".join(str(i.get(n, "")) for n in names) for i in inputs]
        return self._rank(self._proba(texts), params)


@register("tabular", "sklearn")
class SklearnTabularPredictor(_SklearnPredictor):
    """Pipeline sklearn complet (pretraitement + modele) qui prend un DataFrame."""

    def predict(self, inputs, params):
        import pandas as pd

        frame = pd.DataFrame(inputs, columns=self._field_names("number", "integer", "category"))
        return self._rank(self._proba(frame), params)


# ------------------------------------------------------------------ ONNX


class _OnnxPredictor(BasePredictor):
    def load(self) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(self.meta.runtime.get("threads", 1))  # peu de CPU et de RAM sur Render
        self.session = ort.InferenceSession(str(self.path), opts, providers=["CPUExecutionProvider"])
        self.input_names = [i.name for i in self.session.get_inputs()]
        self.labels = self.meta.labels

    def _activate(self, logits: np.ndarray) -> np.ndarray:
        if self.meta.runtime.get("activation", "softmax") == "sigmoid":  # multi-label
            return sigmoid(logits)
        return softmax(logits)


@register("text_classification", "onnx")
class OnnxTextPredictor(_OnnxPredictor):
    """Transformer (DistilBERT, MiniLM...) exporte en ONNX. Tokenizer `tokenizer.json` dans le meme dossier.
    Pas de torch ni de transformers a l'execution : c'est ce qui rend l'image assez legere pour Render."""

    def load(self) -> None:
        from tokenizers import Tokenizer

        super().load()
        self.tokenizer = Tokenizer.from_file(str(self.directory / self.meta.runtime.get("tokenizer", "tokenizer.json")))
        self.tokenizer.enable_truncation(max_length=int(self.meta.runtime.get("max_length", 48)))
        self.tokenizer.enable_padding()

    def scores(self, texts: list[str]) -> np.ndarray:
        """Probabilite de chaque label pour chaque texte (matrice n x labels)."""
        enc = self.tokenizer.encode_batch(texts)
        feeds = {
            "input_ids": np.array([e.ids for e in enc], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
            "token_type_ids": np.array([e.type_ids for e in enc], dtype=np.int64),
        }
        logits = self.session.run(None, {k: v for k, v in feeds.items() if k in self.input_names})[0]
        return self._activate(logits)

    def predict(self, inputs, params):
        names = self._field_names("text")
        texts = [" ".join(str(i.get(n, "")) for n in names) for i in inputs]
        return [select_scores(row, self.labels, params) for row in self.scores(texts)]


@register("image_classification", "onnx")
class OnnxImagePredictor(_OnnxPredictor):
    """Classifieur d'images ONNX (MobileNetV2, ResNet18...). L'image arrive en base64 dans le JSON."""

    def predict(self, inputs, params):
        field = self._field_names("image")[0]
        batch = np.stack([self._preprocess(i[field]) for i in inputs])
        logits = self.session.run(None, {self.input_names[0]: batch})[0]
        return [select_scores(row, self.labels, params) for row in self._activate(logits)]

    def _preprocess(self, b64: str) -> np.ndarray:
        from PIL import Image, UnidentifiedImageError

        try:
            image = Image.open(io.BytesIO(base64.b64decode(b64, validate=True))).convert("RGB")
        except (binascii.Error, UnidentifiedImageError, OSError) as e:
            raise InvalidInput("image illisible : envoyer un JPEG ou un PNG encode en base64") from e
        size = int(self.meta.runtime.get("size", 224))
        scale = size * 256 // 224  # redimensionne le petit cote a 256 puis recadre au centre (preprocessing ImageNet)
        w, h = image.size
        ratio = scale / min(w, h)
        image = image.resize((max(size, round(w * ratio)), max(size, round(h * ratio))))
        left, top = (image.width - size) // 2, (image.height - size) // 2
        image = image.crop((left, top, left + size, top + size))
        mean = np.array(self.meta.runtime.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32)
        std = np.array(self.meta.runtime.get("std", [0.229, 0.224, 0.225]), dtype=np.float32)
        arr = (np.asarray(image, dtype=np.float32) / 255.0 - mean) / std
        return arr.transpose(2, 0, 1)  # HWC -> CHW
