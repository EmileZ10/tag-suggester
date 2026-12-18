# TYPE DE TEST : GREY BOX (integration) : l'API est appelee comme un client (TestClient, routes HTTP) avec de vrais
# petits modeles, mais on connait la structure (dossier models/, variables d'environnement) pour preparer les cas.
import json
import shutil

import pytest
from fastapi.testclient import TestClient

import api


@pytest.fixture()
def models_copy(models_dir, tmp_path):
    """Copie jetable du dossier models/ : chaque test peut y ajouter ou casser un modele."""
    target = tmp_path / "models"
    shutil.copytree(models_dir, target)
    return target


@pytest.fixture()
def client(models_copy, monkeypatch):
    monkeypatch.setenv("MODELS_DIR", str(models_copy))
    monkeypatch.setenv("DEFAULT_MODEL", "mini_tabular")
    monkeypatch.setenv("APP_ENV", "preprod")
    monkeypatch.setenv("ADMIN_TOKEN", "secret")
    with TestClient(api.app) as c:
        yield c


TITLE = {"title": "pandas dataframe merge help"}


def test_health_reports_env_and_models(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["env"] == "preprod"
    assert body["models_loaded"] == ["mini_tabular", "mini_text"] and body["models_failed"] == {}
    assert body["default_model"] == "mini_tabular"


def test_list_models(client):
    body = client.get("/models").json()
    assert body["default_model"] == "mini_tabular"
    names = {m["name"]: m for m in body["models"]}
    assert set(names) == {"mini_text", "mini_tabular"}
    assert names["mini_text"]["task"] == "text_classification" and names["mini_text"]["metrics"]["f1_micro"] > 0


def test_model_details_expose_schema_labels_and_metrics(client):
    body = client.get("/models/mini_tabular").json()
    assert [f["name"] for f in body["input_schema"]["fields"]] == ["age", "income", "city"]
    assert body["labels"] == ["basic", "premium"] and body["metrics"]["accuracy"] > 0.6
    assert body["trained_on"]["dataset"] == "tabular.csv"
    assert "model_file" not in body  # detail interne


def test_unknown_model_is_404(client):
    assert client.get("/models/nope").status_code == 404
    assert client.post("/models/nope/predict", json={"inputs": {}}).status_code == 404


def test_predict_text(client):
    r = client.post("/models/mini_text/predict", json={"inputs": TITLE, "params": {"top_k": 2, "threshold": 0}})
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "mini_text" and body["prediction"][0]["label"] == "python" and len(body["prediction"]) == 2
    assert body["latency_ms"] >= 0


def test_predict_tabular(client):
    r = client.post("/models/mini_tabular/predict", json={"inputs": {"age": 33, "income": 90, "city": "Nice"}, "params": {"top_k": 1}})
    assert r.status_code == 200 and r.json()["prediction"][0]["label"] == "premium"


def test_predict_batch(client):
    inputs = [{"title": "pandas dataframe"}, {"title": "mysql index query"}]
    r = client.post("/models/mini_text/predict/batch", json={"inputs": inputs, "params": {"top_k": 1}})
    assert r.status_code == 200
    assert [p["labels"][0]["label"] for p in r.json()["predictions"]] == ["python", "sql"]


def test_batch_size_is_limited(client):
    r = client.post("/models/mini_text/predict/batch", json={"inputs": [TITLE] * 65})
    assert r.status_code == 422


@pytest.mark.parametrize("model,body", [
    ("mini_text", {"inputs": {}}),                                              # champ obligatoire absent
    ("mini_text", {"inputs": {"title": "x", "autre": 1}}),                      # champ inconnu
    ("mini_text", {"inputs": {"title": 42}}),                                   # mauvais type
    ("mini_text", {"inputs": {"title": "x" * 300}}),                            # trop long
    ("mini_text", {"inputs": TITLE, "params": {"top_k": 50}}),                  # reglage hors bornes
    ("mini_text", {"inputs": TITLE, "params": {"temperature": 1}}),             # reglage inconnu
    ("mini_tabular", {"inputs": {"age": 30, "income": 50, "city": "Mars"}}),    # valeur hors liste
    ("mini_tabular", {"inputs": {"age": "trente", "income": 50, "city": "Lyon"}}),
    ("mini_text", {"pas_inputs": 1}),                                           # corps mal forme
])
def test_invalid_input_is_422_never_500(client, model, body):
    r = client.post(f"/models/{model}/predict", json=body)
    assert r.status_code == 422, r.text


def test_422_lists_every_problem(client):
    r = client.post("/models/mini_tabular/predict", json={"inputs": {"age": "x", "city": "Mars", "extra": 1}})
    assert r.status_code == 422 and len(r.json()["detail"]) == 3


# ---- /reload


def test_reload_needs_a_valid_token(client):
    assert client.post("/reload").status_code == 401
    assert client.post("/reload", headers={"X-Admin-Token": "mauvais"}).status_code == 401


def test_reload_is_disabled_without_server_token(client, monkeypatch):
    monkeypatch.delenv("ADMIN_TOKEN")
    assert client.post("/reload", headers={"X-Admin-Token": "secret"}).status_code == 403


def test_reload_picks_up_a_new_model_without_restart(client, models_copy):
    """Le scenario central : on depose un dossier, on appelle /reload, le modele est servi. Aucun code modifie."""
    assert "extra" not in client.get("/health").json()["models_loaded"]
    shutil.copytree(models_copy / "mini_text", models_copy / "extra")
    meta_path = models_copy / "extra" / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.update(name="extra", version="2.0.0")
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    r = client.post("/reload", headers={"X-Admin-Token": "secret"})
    assert r.status_code == 200 and "extra" in r.json()["models_loaded"]
    assert client.get("/models/extra").json()["version"] == "2.0.0"
    assert client.post("/models/extra/predict", json={"inputs": TITLE}).status_code == 200


def test_reload_removes_deleted_model(client, models_copy):
    shutil.rmtree(models_copy / "mini_text")
    client.post("/reload", headers={"X-Admin-Token": "secret"})
    assert client.get("/models/mini_text").status_code == 404


def test_broken_model_is_reported_but_does_not_stop_the_others(client, models_copy):
    broken = models_copy / "casse"
    broken.mkdir()
    (broken / "metadata.json").write_text("{pas du json", encoding="utf-8")
    body = client.post("/reload", headers={"X-Admin-Token": "secret"}).json()
    assert "mini_text" in body["models_loaded"] and "casse" in body["models_failed"]
    assert "illisible" in client.get("/health").json()["models_failed"]["casse"]
    assert client.post("/models/mini_text/predict", json={"inputs": TITLE}).status_code == 200


def test_default_model_falls_back_when_unknown(client, monkeypatch):
    monkeypatch.setenv("DEFAULT_MODEL", "n_existe_pas")
    assert client.get("/health").json()["default_model"] == "mini_tabular"  # repli : premier modele par ordre alphabetique


def test_empty_models_dir_gives_degraded_health(tmp_path, monkeypatch):
    monkeypatch.setenv("MODELS_DIR", str(tmp_path / "vide"))
    with TestClient(api.app) as c:
        body = c.get("/health").json()
        assert body["status"] == "degraded" and body["models_loaded"] == [] and c.get("/models").json()["models"] == []
