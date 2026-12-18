# TYPE DE TEST : BLACK BOX (systeme) : requetes HTTP sur une API DEJA LANCEE, sans rien connaitre de son code.
#   docker compose up -d --wait && BASE_URL=http://localhost:8000 APP_URL=http://localhost:8501 pytest tests/system
#   BASE_URL=https://<api-preprod>.onrender.com pytest tests/system        (smoke tests sur Render)
# Sans BASE_URL, ces tests sont ignores (ils ne tournent pas avec les tests unitaires).
import os
import sys
import time
from pathlib import Path

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "acceptance"))
from oat import sample_value  # noqa: E402  (valeur d'exemple generee depuis le schema)

BASE_URL = (os.getenv("BASE_URL") or "").rstrip("/")
APP_URL = (os.getenv("APP_URL") or "").rstrip("/")
pytestmark = pytest.mark.skipif(not BASE_URL, reason="BASE_URL non defini : aucune API a tester")


@pytest.fixture(scope="module")
def api_ready():
    """Attend l'API (reveil de Render gratuit : jusqu'a ~2 minutes)."""
    deadline = time.time() + float(os.getenv("WAIT_S", "150"))
    while time.time() < deadline:
        try:
            if requests.get(f"{BASE_URL}/health", timeout=10).status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(3)
    pytest.fail("l'API ne repond pas")


def get(path):
    return requests.get(f"{BASE_URL}{path}", timeout=30)


def test_health(api_ready):
    body = get("/health").json()
    assert body["status"] == "ok" and body["models_loaded"] and not body["models_failed"]
    assert body["env"] in {"dev", "preprod", "prod"}


def test_models_are_listed_with_default(api_ready):
    body = get("/models").json()
    assert body["models"] and body["default_model"] in {m["name"] for m in body["models"]}


def test_every_model_predicts_from_its_own_schema(api_ready):
    for m in get("/models").json()["models"]:
        details = get(f"/models/{m['name']}").json()
        assert details["labels"] and details["metrics"] and details["trained_on"]["dataset"]
        inputs = {f["name"]: sample_value(f) for f in details["input_schema"]["fields"]}
        r = requests.post(f"{BASE_URL}/models/{m['name']}/predict", json={"inputs": inputs}, timeout=60)
        assert r.status_code == 200, f"{m['name']}: {r.text}"
        top = r.json()["prediction"][0]
        assert top["label"] in details["labels"] and 0 <= top["score"] <= 1


def test_invalid_input_is_a_clean_422(api_ready):
    name = get("/models").json()["models"][0]["name"]
    r = requests.post(f"{BASE_URL}/models/{name}/predict", json={"inputs": {"__nope__": 1}}, timeout=30)
    assert r.status_code == 422


def test_reload_is_protected(api_ready):
    assert requests.post(f"{BASE_URL}/reload", timeout=30).status_code in (401, 403)


@pytest.mark.skipif(not APP_URL, reason="APP_URL non defini : Streamlit non teste")
def test_streamlit_is_up(api_ready):
    assert requests.get(f"{APP_URL}/_stcore/health", timeout=60).text.strip() == "ok"
