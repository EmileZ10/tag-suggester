"""Bonus vision : exporte MobileNetV2 (pre-entraine ImageNet, torchvision) en ONNX dans models/cv_mobilenetv2/.

    python export_cv_onnx.py

Aucune modification de l'API ni du Streamlit n'est necessaire : le dossier produit (model.onnx + metadata.json) suffit,
le predicteur image_classification/onnx de predictors.py existait deja. Necessite torch + torchvision (requirements-train.txt).
"""
from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import torch
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

OUT = Path("models/cv_mobilenetv2")


def main() -> None:
    weights = MobileNet_V2_Weights.IMAGENET1K_V1
    model = mobilenet_v2(weights=weights).eval()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model, torch.zeros(1, 3, 224, 224), str(OUT / "model.onnx"), input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17, dynamo=False,
    )
    meta = {
        "name": OUT.name,
        "version": "1.0.0",
        "task": "image_classification",
        "framework": "onnx",
        "description": "MobileNetV2 pre-entraine sur ImageNet (1000 classes). Envoyer une photo JPEG ou PNG.",
        "input_schema": {"fields": [{"name": "image", "type": "image", "label": "Photo", "help": "JPEG ou PNG"}]},
        "parameters": [{"name": "top_k", "type": "integer", "label": "Nombre de resultats", "min": 1, "max": 10, "default": 5}],
        "labels": weights.meta["categories"],
        "multilabel": False,
        # chiffre publie par torchvision (ImageNet val), non mesure ici
        "metrics": {"imagenet_top1_published": round(weights.meta["_metrics"]["ImageNet-1K"]["acc@1"] / 100, 4)},
        "trained_on": {"dataset": "ImageNet-1K (pre-entraine torchvision)", "date": datetime.now(UTC).isoformat(timespec="seconds")},
        "model_file": "model.onnx",
        "runtime": {"size": 224, "activation": "softmax", "threads": 1,
                    "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
                    "size_mb": round((OUT / "model.onnx").stat().st_size / 1e6, 1)},
    }
    (OUT / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"ecrit dans {OUT} ({meta['runtime']['size_mb']} Mo)")


if __name__ == "__main__":
    main()
