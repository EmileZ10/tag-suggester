# TYPE DE TEST : WHITE BOX (unitaire) : pipeline d'entrainement (train.py) et porte qualite (evaluate.py).
import json
import sys

import pandas as pd
import pytest
import yaml

import evaluate
import train
from metadata import read_metadata
from tests.conftest import TABULAR_CONFIG, TEXT_CONFIG, write_config


def test_training_writes_model_and_valid_metadata(models_dir):
    meta = read_metadata(models_dir / "mini_text")  # read_metadata valide aussi l'existence du fichier modele
    assert (models_dir / "mini_text" / "model.joblib").stat().st_size > 0
    assert meta.metrics["f1_micro"] > 0.5 and 0 < meta.metrics["precision_at_1"] <= 1
    assert meta.trained_on.dataset == "text.csv" and meta.trained_on.rows and len(meta.trained_on.sha256) == 16
    assert meta.quality_gate["metric"] == "f1_micro"


def test_tabular_schema_is_inferred_from_data(models_dir):
    fields = {f.name: f for f in read_metadata(models_dir / "mini_tabular").input_schema.fields}
    assert fields["city"].values == ["Lyon", "Nice", "Paris"]
    assert fields["age"].min >= 18 and fields["age"].max <= 70  # bornes deduites des donnees
    assert read_metadata(models_dir / "mini_tabular").labels == ["basic", "premium"]


def test_training_is_reproducible(text_dataset, tmp_path):
    cfg = write_config(tmp_path / "c.yaml", TEXT_CONFIG)
    a = train.run(text_dataset, cfg, tmp_path / "a")
    b = train.run(text_dataset, cfg, tmp_path / "b")
    assert a["metrics"] == b["metrics"] and a["labels"] == b["labels"]


def test_version_can_be_forced(text_dataset, tmp_path):
    meta = train.run(text_dataset, write_config(tmp_path / "c.yaml", TEXT_CONFIG), tmp_path / "m", version="9.9.9")
    assert meta["version"] == "9.9.9"


def test_new_dataset_needs_only_a_new_config(tmp_path):
    """Un autre dataset (autres colonnes, une seule etiquette par ligne) : aucun code a modifier."""
    rows = [{"review": f"{'great' if i % 2 else 'awful'} product number {i % 7}", "sentiment": "pos" if i % 2 else "neg"} for i in range(200)]
    csv = tmp_path / "reviews.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    cfg = {**TEXT_CONFIG, "name": "reviews", "inputs": [{"name": "review", "type": "text"}], "target": "sentiment",
           "multilabel": False, "labels": {"max": 5, "min_count": 5}, "quality_gate": {"metric": "accuracy", "min": 0.8}}
    cfg.pop("group_by")
    meta = train.run(csv, write_config(tmp_path / "r.yaml", cfg), tmp_path / "m")
    assert meta["labels"] == ["neg", "pos"] and meta["multilabel"] is False
    assert meta["metrics"]["accuracy"] > 0.9
    assert [p["name"] for p in meta["parameters"]] == ["top_k"]  # pas de seuil pour du mono-label


def test_missing_column_is_explained(text_dataset, tmp_path):
    cfg = {**TEXT_CONFIG, "inputs": [{"name": "inexistante", "type": "text"}]}
    with pytest.raises(train.ConfigError, match="inexistante"):
        train.run(text_dataset, write_config(tmp_path / "c.yaml", cfg), tmp_path / "m")


@pytest.mark.parametrize("missing", ["name", "task", "target", "inputs"])
def test_config_requires_core_fields(tmp_path, missing):
    cfg = {k: v for k, v in TEXT_CONFIG.items() if k != missing}
    with pytest.raises(train.ConfigError, match=missing):
        train.load_config(write_config(tmp_path / "c.yaml", cfg))


def test_unknown_task_is_refused(tmp_path):
    with pytest.raises(train.ConfigError, match="task"):
        train.load_config(write_config(tmp_path / "c.yaml", {**TEXT_CONFIG, "task": "speech"}))


def test_too_small_dataset_is_refused(tmp_path):
    csv = tmp_path / "tiny.csv"
    pd.DataFrame({"post_id": [1, 2], "tag_name": ["a", "b"], "title": ["x", "y"]}).to_csv(csv, index=False)
    with pytest.raises(train.ConfigError, match="trop petit"):
        train.run(csv, write_config(tmp_path / "c.yaml", TEXT_CONFIG), tmp_path / "m")


def test_cli_returns_2_on_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["train.py", "--dataset", str(tmp_path / "nope.csv"), "--config", str(write_config(tmp_path / "c.yaml", TABULAR_CONFIG))])
    assert train.main() == 2
    assert "Erreur" in capsys.readouterr().err


# ---- porte qualite


GATE = {"metric": "f1_micro", "min": 0.4, "max_drop": 0.02}


def test_gate_passes_when_better_or_within_tolerance():
    assert evaluate.decide({"f1_micro": 0.6}, {"f1_micro": 0.5}, GATE)[0]
    assert evaluate.decide({"f1_micro": 0.49}, {"f1_micro": 0.5}, GATE)[0]  # -0.01 : dans la tolerance de 0.02


def test_gate_refuses_worse_model_beyond_tolerance():
    ok, reasons = evaluate.decide({"f1_micro": 0.46}, {"f1_micro": 0.5}, GATE)
    assert not ok and any("moins bon" in r for r in reasons)


def test_gate_refuses_below_absolute_minimum_even_without_baseline():
    assert not evaluate.decide({"f1_micro": 0.3}, None, GATE)[0]
    assert evaluate.decide({"f1_micro": 0.45}, None, GATE)[0]  # premier deploiement : seul le minimum compte


def test_gate_refuses_missing_metric():
    ok, reasons = evaluate.decide({"accuracy": 0.9}, None, GATE)
    assert not ok and "f1_micro" in reasons[0]


def test_gate_without_metric_in_config_is_refused():
    assert not evaluate.decide({"f1_micro": 0.9}, None, {})[0]


def _cli(monkeypatch, tmp_path, candidate_f1, baseline_f1):
    cand = tmp_path / "cand"
    cand.mkdir(exist_ok=True)
    (cand / "metadata.json").write_text(json.dumps({"metrics": {"f1_micro": candidate_f1}}), encoding="utf-8")
    cfg = tmp_path / "gate.yaml"
    cfg.write_text(yaml.safe_dump({"quality_gate": GATE}), encoding="utf-8")
    argv = ["evaluate.py", "--candidate", str(cand), "--config", str(cfg)]
    if baseline_f1 is not None:
        base = tmp_path / "base.json"
        base.write_text(json.dumps({"metrics": {"f1_micro": baseline_f1}}), encoding="utf-8")
        argv += ["--baseline", str(base)]
    monkeypatch.setattr(sys, "argv", argv)
    return evaluate.main()


def test_cli_exit_codes(monkeypatch, tmp_path):
    assert _cli(monkeypatch, tmp_path, 0.6, 0.5) == 0
    assert _cli(monkeypatch, tmp_path, 0.42, 0.6) == 1  # moins bon : code non nul, la CI s'arrete
    assert _cli(monkeypatch, tmp_path, 0.6, None) == 0


def test_cli_missing_baseline_file_means_nothing_in_prod(monkeypatch, tmp_path):
    cand = tmp_path / "cand"
    cand.mkdir()
    (cand / "metadata.json").write_text(json.dumps({"metrics": {"f1_micro": 0.6}}), encoding="utf-8")
    cfg = tmp_path / "gate.yaml"
    cfg.write_text(yaml.safe_dump({"quality_gate": GATE}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--candidate", str(cand), "--config", str(cfg), "--baseline", str(tmp_path / "absent.json")])
    assert evaluate.main() == 0


def test_cli_usage_error_returns_2(monkeypatch, tmp_path):
    cfg = tmp_path / "gate.yaml"
    cfg.write_text("quality_gate: {metric: f1_micro}", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--candidate", str(tmp_path / "rien"), "--config", str(cfg)])
    assert evaluate.main() == 2
