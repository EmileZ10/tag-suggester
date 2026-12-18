# TYPE DE TEST : WHITE BOX (unitaire) : factory de predicteurs, selection des scores, pretraitement d'image.
import base64
import io
from pathlib import Path

import numpy as np
import pytest

from metadata import Metadata, read_metadata
from predictors import (
    InvalidInput,
    OnnxImagePredictor,
    OnnxTextPredictor,
    SklearnTabularPredictor,
    SklearnTextPredictor,
    UnsupportedModel,
    create_predictor,
    select_scores,
    softmax,
)

REPO_MODELS = Path(__file__).resolve().parents[2] / "models"


# ---- factory


def test_factory_picks_class_from_metadata(models_dir):
    text = create_predictor(read_metadata(models_dir / "mini_text"), models_dir / "mini_text")
    tabular = create_predictor(read_metadata(models_dir / "mini_tabular"), models_dir / "mini_tabular")
    assert isinstance(text, SklearnTextPredictor)
    assert isinstance(tabular, SklearnTabularPredictor)


def test_factory_picks_onnx_classes(models_dir):
    base = read_metadata(models_dir / "mini_text").model_dump()
    assert isinstance(create_predictor(Metadata(**{**base, "framework": "onnx"}), models_dir / "mini_text"), OnnxTextPredictor)
    image = {**base, "task": "image_classification", "framework": "onnx",
             "input_schema": {"fields": [{"name": "img", "type": "image"}]}}
    assert isinstance(create_predictor(Metadata(**image), models_dir / "mini_text"), OnnxImagePredictor)


def test_factory_rejects_unsupported_combination(models_dir):
    base = read_metadata(models_dir / "mini_text").model_dump()
    with pytest.raises(UnsupportedModel, match="pas de predicteur"):
        create_predictor(Metadata(**{**base, "task": "tabular", "framework": "onnx"}), models_dir / "mini_text")


# ---- selection des scores


LABELS = ["a", "b", "c", "d"]


def test_select_respects_top_k_and_threshold():
    out = select_scores(np.array([0.9, 0.5, 0.4, 0.1]), LABELS, {"top_k": 3, "threshold": 0.3})
    assert [r["label"] for r in out] == ["a", "b", "c"]
    out = select_scores(np.array([0.9, 0.5, 0.4, 0.1]), LABELS, {"top_k": 3, "threshold": 0.45})
    assert [r["label"] for r in out] == ["a", "b"]


def test_select_always_returns_at_least_one():
    out = select_scores(np.array([0.2, 0.1, 0.05, 0.01]), LABELS, {"top_k": 3, "threshold": 0.9})
    assert [r["label"] for r in out] == ["a"]


def test_scores_are_sorted_and_rounded():
    out = select_scores(np.array([0.1, 0.123456, 0.7, 0.2]), LABELS, {"top_k": 4})
    assert [r["label"] for r in out] == ["c", "d", "b", "a"]
    assert out[2]["score"] == 0.1235


def test_softmax_sums_to_one():
    p = softmax(np.array([[1.0, 2.0, 3.0], [1000.0, 1000.0, 1000.0]]))  # grandes valeurs : pas de depassement
    assert np.allclose(p.sum(axis=1), 1) and np.isfinite(p).all()


# ---- predicteurs sklearn sur de vrais petits modeles


def test_text_predictor_predicts_known_topic(models_dir):
    meta = read_metadata(models_dir / "mini_text")
    predictor = create_predictor(meta, models_dir / "mini_text")
    predictor.load()
    [result] = predictor.predict([{"title": "pandas dataframe merge help"}], {"top_k": 2, "threshold": 0.0})
    assert result[0]["label"] == "python"


def test_tabular_predictor_follows_income_rule(models_dir):
    predictor = create_predictor(read_metadata(models_dir / "mini_tabular"), models_dir / "mini_tabular")
    predictor.load()
    rich, poor = predictor.predict([{"age": 40, "income": 95.0, "city": "Lyon"}, {"age": 40, "income": 15.0, "city": "Lyon"}], {"top_k": 1})
    assert rich[0]["label"] == "premium" and poor[0]["label"] == "basic"


def test_label_count_mismatch_is_detected(models_dir, tmp_path):
    import shutil

    shutil.copytree(models_dir / "mini_text", tmp_path / "mini_text")
    meta = read_metadata(tmp_path / "mini_text").model_dump()
    meta["labels"] = meta["labels"][:-1]
    predictor = create_predictor(Metadata(**meta), tmp_path / "mini_text")
    predictor.load()
    with pytest.raises(ValueError, match="labels"):
        predictor.predict([{"title": "x"}], {})


# ---- pretraitement d'image


def _image_predictor(tmp_path) -> OnnxImagePredictor:
    meta = Metadata(
        name="img", version="1", task="image_classification", framework="onnx", model_file="model.onnx",
        input_schema={"fields": [{"name": "image", "type": "image"}]}, labels=["a", "b"],
        trained_on={"dataset": "x", "date": "2026-01-01"}, runtime={"size": 224},
    )
    return OnnxImagePredictor(meta, tmp_path)  # pas de load() : on ne teste que le pretraitement


def _png(width: int, height: int) -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (width, height), (10, 200, 90)).save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


@pytest.mark.parametrize("size", [(64, 64), (500, 200), (200, 500)])
def test_image_preprocessing_shape(tmp_path, size):
    arr = _image_predictor(tmp_path)._preprocess(_png(*size))
    assert arr.shape == (3, 224, 224) and arr.dtype == np.float32


def test_image_preprocessing_normalizes(tmp_path):
    arr = _image_predictor(tmp_path)._preprocess(_png(100, 100))
    assert arr[1].mean() == pytest.approx((200 / 255 - 0.456) / 0.224, abs=1e-3)  # canal vert normalise


@pytest.mark.parametrize("bad", ["pas-du-base64!!", base64.b64encode(b"ce n'est pas une image").decode()])
def test_unreadable_image_raises_invalid_input(tmp_path, bad):
    with pytest.raises(InvalidInput):
        _image_predictor(tmp_path)._preprocess(bad)


# ---- ONNX texte sur le vrai modele du depot (saute s'il est absent)


@pytest.mark.skipif(not (REPO_MODELS / "tags_distilbert" / "model.onnx").exists(), reason="modele ONNX absent du depot")
def test_onnx_text_model_from_repo():
    directory = REPO_MODELS / "tags_distilbert"
    predictor = create_predictor(read_metadata(directory), directory)
    predictor.load()
    [result] = predictor.predict([{"title": "How to read a CSV file in Python?"}], {"top_k": 3, "threshold": 0.3})
    assert result[0]["label"] == "python"
    assert predictor.scores(["a", "a much longer title " * 30]).shape == (2, len(predictor.labels))  # padding + troncature
