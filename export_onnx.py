"""Convertit le DistilBERT fine-tune (model_bert_Emile_Zanna.pt) en modele ONNX quantifie (int8) pour l'API.

    python export_onnx.py                      # ecrit models/tags_distilbert/

Pourquoi : l'API en PyTorch + transformers depasse la RAM de Render gratuit (512 Mo). En ONNX int8 le modele pese
~4x moins et l'API n'a plus besoin de torch ni de transformers (seulement onnxruntime + tokenizers).
Necessite torch et transformers (requirements-train.txt) : c'est un outil de developpement, pas de l'execution.
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.metrics import f1_score
from transformers import AutoConfig, AutoModelForSequenceClassification

from data import load
from metadata import read_metadata
from predictors import create_predictor

MAX_LENGTH = 48  # meme valeur qu'a l'entrainement
THRESHOLD = 0.3


def export(checkpoint: Path, base: Path, out: Path, version: str) -> dict:
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    tags = list(saved["tags"])
    config = AutoConfig.from_pretrained(base, num_labels=len(tags), problem_type="multi_label_classification")
    model = AutoModelForSequenceClassification.from_config(config)
    model.load_state_dict(saved["state_dict"])
    model.eval()

    out.mkdir(parents=True, exist_ok=True)
    dummy = {"input_ids": torch.ones(1, MAX_LENGTH, dtype=torch.long), "attention_mask": torch.ones(1, MAX_LENGTH, dtype=torch.long)}
    with tempfile.TemporaryDirectory() as tmp:
        fp32 = Path(tmp) / "model_fp32.onnx"
        torch.onnx.export(
            model, (dummy["input_ids"], dummy["attention_mask"]), str(fp32),
            input_names=["input_ids", "attention_mask"], output_names=["logits"],
            dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"}, "logits": {0: "batch"}},
            opset_version=17, dynamo=False,
        )
        quantize_dynamic(fp32, out / "model.onnx", weight_type=QuantType.QInt8)  # poids en int8
        fp32_mb = fp32.stat().st_size / 1e6
    shutil.copy(base / "tokenizer.json", out / "tokenizer.json")

    meta = {
        "name": out.name,
        "version": version,
        "task": "text_classification",
        "framework": "onnx",
        "description": "DistilBERT fine-tune, quantifie en int8 (ONNX). Suggere les tags d'une question Stack Overflow.",
        "input_schema": {"fields": [{"name": "title", "type": "text", "label": "Titre de la question",
                                     "help": "Colle le titre d'une question Stack Overflow, en anglais.", "max_length": 500}]},
        "parameters": [
            {"name": "threshold", "type": "number", "label": "Seuil de confiance", "min": 0, "max": 1, "default": THRESHOLD,
             "step": 0.05, "help": "Un tag n'est propose que si le modele en est sur a plus de ce niveau."},
            {"name": "top_k", "type": "integer", "label": "Tags au maximum", "min": 1, "max": 10, "default": 3},
        ],
        "labels": tags,
        "multilabel": True,
        "metrics": {},
        "trained_on": {"dataset": "stackoverflow_posts.csv", "date": datetime.now(UTC).isoformat(timespec="seconds")},
        "model_file": "model.onnx",
        "runtime": {"tokenizer": "tokenizer.json", "max_length": MAX_LENGTH, "activation": "sigmoid", "threads": 1},
        "quality_gate": {"metric": "f1_micro", "min": 0.35, "max_drop": 0.02},
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # on mesure le modele ONNX lui-meme (celui qui sera servi), avec le predicteur de l'API
    predictor = create_predictor(read_metadata(out), out)
    predictor.load()
    _, X_test, _, Y_test, _ = load()  # meme jeu de test que pour les autres modeles
    probs = np.vstack([predictor.scores(X_test[i:i + 64]) for i in range(0, len(X_test), 64)])
    start = time.perf_counter()
    for text in X_test[:50]:
        predictor.scores([text])
    latency_ms = (time.perf_counter() - start) / 50 * 1000
    meta["metrics"] = {
        "f1_micro": round(float(f1_score(Y_test, probs > THRESHOLD, average="micro", zero_division=0)), 4),
        "precision_at_1": round(float(Y_test[np.arange(len(Y_test)), probs.argmax(axis=1)].mean()), 4),
        "test_size": len(X_test),
    }
    meta["runtime"]["latency_ms_single"] = round(latency_ms, 1)
    meta["runtime"]["size_mb"] = round((out / "model.onnx").stat().st_size / 1e6, 1)
    meta["runtime"]["size_mb_fp32"] = round(fp32_mb, 1)
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=Path("model_bert_Emile_Zanna.pt"))
    parser.add_argument("--base", type=Path, default=Path("bert_base"), help="config + tokenizer.json de DistilBERT")
    parser.add_argument("--out", type=Path, default=Path("models/tags_distilbert"))
    parser.add_argument("--version", default=f"{datetime.now(UTC):%Y.%m.%d}")
    a = parser.parse_args()
    m = export(a.checkpoint, a.base, a.out, a.version)
    print(json.dumps({"metrics": m["metrics"], "runtime": m["runtime"]}, indent=2))
