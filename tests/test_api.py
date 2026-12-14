"""Tests de l'API et du flux depot -> entrainement -> mise en production.
Ils n'ont besoin ni de GPU, ni des poids BERT, ni du vrai jeu de donnees."""
import random
import time

import pytest
from fastapi.testclient import TestClient

import api
import ml_pipeline as mp
import stackexchange

TOPICS = {
    "python": ["pandas dataframe", "list comprehension", "virtualenv pip", "numpy array", "decorator generator"],
    "css": ["flexbox layout", "grid columns", "media query", "stylesheet selector", "margin padding"],
    "sql": ["join tables", "select query", "group by count", "index database", "foreign key"],
}
HEADERS = {"X-Admin-Token": "secret"}


def make_csv(n_posts=300, seed=1):
    """CSV synthetique au meme format que stackoverflow_posts.csv : une ligne par couple (question, tag)."""
    rnd = random.Random(seed)
    lines = ["post_id,tag_name,tag_id,tag_position,title"]
    for pid in range(n_posts):
        tag = rnd.choice(list(TOPICS))
        title = f"how to {rnd.choice(TOPICS[tag])} with {rnd.choice(TOPICS[tag])} problem {pid}"
        lines.append(f"{pid},{tag},1,0,{title}")
    return "\n".join(lines).encode()


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(mp, "STORE", tmp_path)  # chaque test a son propre stockage
    base = tmp_path / "base.csv"
    base.write_bytes(make_csv(300))
    monkeypatch.setattr(mp, "BASE_DATASET", base)  # donnees d'origine de test (300 questions)
    monkeypatch.setattr(api, "BERT_PATH", str(tmp_path / "absent.pt"))  # pas de BERT en test
    monkeypatch.setattr(api, "BERT_URL", None)
    monkeypatch.setenv("ADMIN_TOKEN", "secret")
    mp._job.clear()
    mp._job["state"] = "idle"
    with TestClient(api.app) as c:
        yield c


def wait_training(client, timeout=120):
    end = time.time() + timeout
    while time.time() < end:
        st = client.get("/admin/train/status", headers=HEADERS).json()
        if st["state"] != "running":
            return st
        time.sleep(0.5)
    raise AssertionError("entrainement trop long")


def test_health_and_predict_with_shipped_model(client):
    h = client.get("/health").json()
    assert h["models_loaded"] == ["ml"] and h["ml_version"] == "baseline"
    r = client.post("/predict", json={"title": "How to read a CSV file in Python?", "model": "ml"})
    assert r.status_code == 200 and r.json()["tags"]


def test_bert_absent_gives_503(client):
    assert client.post("/predict", json={"title": "x", "model": "bert"}).status_code == 503


def test_predict_rejects_bad_input(client):
    assert client.post("/predict", json={"title": ""}).status_code == 422
    assert client.post("/predict/batch", json={"titles": []}).status_code == 422


def test_admin_needs_token(client, monkeypatch):
    assert client.get("/admin/models").status_code == 401
    assert client.get("/admin/models", headers={"X-Admin-Token": "wrong"}).status_code == 401
    monkeypatch.delenv("ADMIN_TOKEN")
    assert client.get("/admin/models", headers=HEADERS).status_code == 403  # admin coupe si pas de jeton serveur


@pytest.mark.parametrize("body, fragment", [
    (b"", "vide"),
    (b"a,b\n1,2\n", "Colonnes manquantes"),
    (b"post_id,title,tag_name\n1,hello,python\n", "au moins"),
])
def test_upload_rejects_invalid_csv(client, body, fragment):
    r = client.post("/admin/datasets", content=body, headers=HEADERS)
    assert r.status_code == 422 and fragment in r.json()["detail"]


def test_ids_cannot_escape_the_store(client):
    assert client.post("/admin/models/bad.id/activate", headers=HEADERS).status_code == 404
    assert client.post("/admin/train", json={"dataset_id": "../x"}, headers=HEADERS).status_code == 404


def test_upload_train_promote_rollback(client):
    # 1. depot
    up = client.post("/admin/datasets", content=make_csv(), headers=HEADERS)
    assert up.status_code == 200
    meta = up.json()
    assert meta["posts"] == 300 and meta["usable_tags"] == 3
    assert [d["id"] for d in client.get("/admin/datasets", headers=HEADERS).json()] == [meta["id"]]

    # 2. entrainement : la production ne bouge pas
    assert client.post("/admin/train", json={"dataset_id": meta["id"]}, headers=HEADERS).status_code == 200
    st = wait_training(client)
    assert st["state"] == "done", st
    version = st["result"]["id"]
    assert st["result"]["f1_micro"] > 0.8
    assert client.get("/health").json()["ml_version"] == "baseline"

    # 3. mise en production : le nouveau modele repond avec SES tags
    assert client.post(f"/admin/models/{version}/activate", headers=HEADERS).status_code == 200
    assert client.get("/health").json()["ml_version"] == version
    tags = client.post("/predict", json={"title": "how to flexbox layout with grid columns", "model": "ml"}).json()["tags"]
    assert tags[0] == "css"
    listing = client.get("/admin/models", headers=HEADERS).json()
    assert listing["active"] == version and {v["id"] for v in listing["versions"]} == {version, "baseline"}

    # 4. retour arriere
    assert client.post("/admin/models/baseline/activate", headers=HEADERS).status_code == 200
    assert client.get("/health").json()["ml_version"] == "baseline"


def test_active_version_survives_restart(client, tmp_path):
    meta = client.post("/admin/datasets", content=make_csv(), headers=HEADERS).json()
    client.post("/admin/train", json={"dataset_id": meta["id"]}, headers=HEADERS)
    version = wait_training(client)["result"]["id"]
    client.post(f"/admin/models/{version}/activate", headers=HEADERS)
    with TestClient(api.app) as restarted:  # nouveau demarrage de l'application
        assert restarted.get("/health").json()["ml_version"] == version


def test_unknown_active_version_falls_back_to_baseline(tmp_path, monkeypatch):
    monkeypatch.setattr(mp, "STORE", tmp_path)
    mp.activate(mp.BASELINE_ID)
    (tmp_path / "current.json").write_text('{"version": "20200101-000000-abcdef"}')  # disque efface entre-temps
    assert mp.active_id() == mp.BASELINE_ID

# ------------------------------------------------------------ recuperation Stack Overflow (API simulee)

def fake_stackexchange(monkeypatch, total=150, first_id=1000):
    """Remplace l'appel reseau par une fausse API qui sert `total` questions par pages de 100."""
    calls = []
    rnd = random.Random(5)

    def fake(params):
        calls.append(dict(params))
        start = (params["page"] - 1) * 100
        items = []
        for i in range(start, min(start + 100, total)):
            tag = rnd.choice(list(TOPICS))
            items.append({"question_id": first_id + i, "creation_date": 1_700_000_000 + i, "tags": [tag],
                          "title": f"it&#39;s how to {rnd.choice(TOPICS[tag])} with {rnd.choice(TOPICS[tag])} {i}"})
        return {"items": items, "has_more": start + 100 < total, "quota_remaining": 250}

    monkeypatch.setattr(stackexchange, "_get_json", fake)
    monkeypatch.setattr(stackexchange.time, "sleep", lambda s: None)
    return calls


def test_fetch_adds_new_questions_and_retrains_on_everything(client, monkeypatch, tmp_path):
    calls = fake_stackexchange(monkeypatch)
    assert client.post("/admin/fetch", json={"count": 150}, headers=HEADERS).status_code == 200
    st = wait_training(client)
    assert st["state"] == "done", st
    assert st["fetched"] == 150
    assert st["result"]["posts"] == 450  # 300 d'origine + 150 recuperees : le modele est reentraine sur TOUT
    assert st["result"]["f1_micro"] > 0.8
    # 2 pages demandees, les plus recentes d'abord (premiere recuperation)
    assert [c["page"] for c in calls] == [1, 2] and calls[0]["order"] == "desc" and "fromdate" not in calls[0]
    # les entites HTML des titres sont decodees
    assert "it's how to" in (tmp_path / "fetched.csv").read_text()
    info = client.get("/admin/fetch/info", headers=HEADERS).json()
    assert info["fetched_posts"] == 150 and info["last_creation_date"] == 1_700_000_000 + 149
    ds = client.get("/admin/datasets", headers=HEADERS).json()
    assert ds[0]["source"] == "stackexchange" and ds[0]["posts"] == 450
    # la production n'a pas bouge : il faut la promouvoir explicitement
    assert client.get("/health").json()["ml_version"] == "baseline"


def test_second_fetch_continues_after_the_last_question(client, monkeypatch):
    fake_stackexchange(monkeypatch)
    client.post("/admin/fetch", json={"count": 150}, headers=HEADERS)
    assert wait_training(client)["state"] == "done"

    calls = fake_stackexchange(monkeypatch, total=0)  # plus rien de nouveau
    client.post("/admin/fetch", json={"count": 150}, headers=HEADERS)
    st = wait_training(client)
    assert calls[0]["order"] == "asc" and calls[0]["fromdate"] == 1_700_000_000 + 149 + 1  # reprend apres la derniere
    assert st["state"] == "failed" and "Aucune nouvelle question" in st["error"]


def test_fetch_failure_is_reported_and_keeps_state(client, monkeypatch):
    def boom(params):
        raise stackexchange.FetchError("Quota Stack Exchange epuise")
    monkeypatch.setattr(stackexchange, "_get_json", boom)
    client.post("/admin/fetch", json={"count": 50}, headers=HEADERS)
    st = wait_training(client)
    assert st["state"] == "failed" and "Quota" in st["error"]
    assert client.get("/admin/fetch/info", headers=HEADERS).json() == {"last_creation_date": None, "fetched_posts": 0}


def test_fetch_route_is_protected_and_validated(client):
    assert client.post("/admin/fetch", json={"count": 50}).status_code == 401
    assert client.post("/admin/fetch", json={"count": 5}, headers=HEADERS).status_code == 422
    assert client.post("/admin/fetch", json={"count": 5000}, headers=HEADERS).status_code == 422


def test_fetch_questions_truncates_and_skips_untagged(monkeypatch):
    fake_stackexchange(monkeypatch, total=250)
    questions, newest = stackexchange.fetch_questions(120)
    assert len(questions) == 120 and newest == max(q["creation_date"] for q in questions)
    assert questions[0]["title"].startswith("it's")


def test_api_error_payload_is_raised(monkeypatch):
    monkeypatch.setattr(stackexchange, "_get_json", lambda p: {"error_id": 502, "error_message": "too many requests"})
    with pytest.raises(stackexchange.FetchError, match="too many requests"):
        stackexchange.fetch_questions(10)