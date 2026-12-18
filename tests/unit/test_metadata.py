# TYPE DE TEST : WHITE BOX (unitaire) : on teste la logique interne de metadata.py avec connaissance du code.
import json
import shutil
from pathlib import Path

import pytest

from metadata import InputError, read_metadata, validate_inputs, validate_params


def meta_of(models_dir: Path, name: str):
    return read_metadata(models_dir / name)


# ---- lecture et validation de metadata.json


def test_valid_metadata_is_read(models_dir):
    meta = meta_of(models_dir, "mini_text")
    assert meta.task == "text_classification" and meta.framework == "sklearn"
    assert "python" in meta.labels and meta.metrics["f1_micro"] > 0


def _copy_with(models_dir: Path, tmp_path: Path, name: str, change) -> Path:
    target = tmp_path / name
    shutil.copytree(models_dir / "mini_text", target)
    data = json.loads((target / "metadata.json").read_text(encoding="utf-8"))
    change(data)
    (target / "metadata.json").write_text(json.dumps(data), encoding="utf-8")
    return target


def test_missing_metadata_file(tmp_path):
    (tmp_path / "vide").mkdir()
    with pytest.raises(ValueError, match="manquant"):
        read_metadata(tmp_path / "vide")


def test_invalid_json(tmp_path):
    d = tmp_path / "casse"
    d.mkdir()
    (d / "metadata.json").write_text("{pas du json", encoding="utf-8")
    with pytest.raises(ValueError, match="illisible"):
        read_metadata(d)


def test_name_must_match_folder(models_dir, tmp_path):
    d = _copy_with(models_dir, tmp_path, "autre_nom", lambda m: None)  # metadata dit mini_text, dossier autre_nom
    with pytest.raises(ValueError, match="dossier"):
        read_metadata(d)


def test_unknown_task_is_rejected(models_dir, tmp_path):
    d = _copy_with(models_dir, tmp_path, "mini_text", lambda m: m.update(task="speech"))
    with pytest.raises(ValueError, match="task"):
        read_metadata(d)


def test_category_field_needs_values(models_dir, tmp_path):
    def change(m):
        m["input_schema"]["fields"][0] = {"name": "ville", "type": "category"}

    d = _copy_with(models_dir, tmp_path, "mini_text", change)
    with pytest.raises(ValueError, match="values"):
        read_metadata(d)


def test_model_file_must_exist(models_dir, tmp_path):
    d = _copy_with(models_dir, tmp_path, "mini_text", lambda m: m.update(model_file="absent.joblib"))
    with pytest.raises(ValueError, match="introuvable"):
        read_metadata(d)


def test_model_file_cannot_escape_folder(models_dir, tmp_path):
    d = _copy_with(models_dir, tmp_path, "mini_text", lambda m: m.update(model_file="../x.joblib"))
    with pytest.raises(ValueError):
        read_metadata(d)


# ---- validation des entrees


def test_text_input_is_stripped(models_dir):
    assert validate_inputs(meta_of(models_dir, "mini_text"), {"title": "  hello  "}) == {"title": "hello"}


@pytest.mark.parametrize("bad", [{}, {"title": ""}, {"title": "   "}, {"title": 5}, {"title": "x" * 201}, {"title": "a", "extra": 1}])
def test_bad_text_inputs(models_dir, bad):
    with pytest.raises(InputError):
        validate_inputs(meta_of(models_dir, "mini_text"), bad)


def test_tabular_inputs_are_typed_and_checked(models_dir):
    meta = meta_of(models_dir, "mini_tabular")
    ok = validate_inputs(meta, {"age": 30, "income": 50, "city": "Lyon"})
    assert ok == {"age": 30, "income": 50.0, "city": "Lyon"}
    with pytest.raises(InputError, match="city"):
        validate_inputs(meta, {"age": 30, "income": 50, "city": "Mars"})
    with pytest.raises(InputError, match="entier"):
        validate_inputs(meta, {"age": 30.5, "income": 50, "city": "Lyon"})
    with pytest.raises(InputError, match="age"):
        validate_inputs(meta, {"age": 5000, "income": 50, "city": "Lyon"})  # borne max deduite des donnees
    with pytest.raises(InputError):
        validate_inputs(meta, {"age": True, "income": 50, "city": "Lyon"})  # un booleen n'est pas un nombre


def test_errors_are_all_reported_at_once(models_dir):
    with pytest.raises(InputError) as e:
        validate_inputs(meta_of(models_dir, "mini_tabular"), {"age": "x", "city": "Mars", "extra": 1})
    assert len(e.value.errors) == 3  # champ inconnu + age invalide + ville hors liste (income a une valeur par defaut)


# ---- reglages


def test_params_get_defaults(models_dir):
    assert validate_params(meta_of(models_dir, "mini_text"), {}) == {"threshold": 0.3, "top_k": 3}


def test_params_override_and_bounds(models_dir):
    meta = meta_of(models_dir, "mini_text")
    assert validate_params(meta, {"top_k": 5})["top_k"] == 5
    with pytest.raises(InputError):
        validate_params(meta, {"threshold": 1.5})
    with pytest.raises(InputError, match="inconnu"):
        validate_params(meta, {"temperature": 1})
