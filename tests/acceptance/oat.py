"""OAT automatiques (Operational Acceptance Tests) : boite noire, uniquement via HTTP sur une URL deployee.

    python tests/acceptance/oat.py https://mon-api-preprod.onrender.com
    python tests/acceptance/oat.py http://localhost:8000 --p95-ms 500 --max-ram-mb 400

Code de sortie 0 si tout est OK, 1 si un test echoue. Les tests humains (UAT, rollback) sont dans docs/acceptance_tests.md.
"""
from __future__ import annotations

import argparse
import base64
import io
import statistics
import sys
import time
from collections.abc import Callable
from typing import Any

import requests

RESULTS: list[tuple[str, str, str]] = []  # (statut, test, detail)


def record(status: str, name: str, detail: str = "") -> None:
    RESULTS.append((status, name, detail))
    print(f"[{status:4}] {name}" + (f" : {detail}" if detail else ""), flush=True)


def check(name: str, fn: Callable[[], str]) -> None:
    """Execute un test : une exception AssertionError = ECHEC, SkipTest = ignore."""
    try:
        record("OK", name, fn())
    except Skip as e:
        record("SKIP", name, str(e))
    except (AssertionError, requests.RequestException) as e:
        record("FAIL", name, str(e) or type(e).__name__)


class Skip(Exception):
    pass


def sample_value(field: dict[str, Any]) -> Any:
    """Valeur d'exemple valide pour un champ, deduite du schema (aucune connaissance du modele)."""
    kind = field["type"]
    if field.get("default") is not None:
        return field["default"]
    if kind == "text":
        return "How do I sort a list of dictionaries in Python?"
    if kind == "category":
        return field["values"][0]
    if kind in ("number", "integer"):
        return field.get("min", 0)
    if kind == "image":
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (64, 64), (120, 80, 200)).save(buf, "PNG")
        return base64.b64encode(buf.getvalue()).decode()
    raise Skip(f"type de champ inconnu : {kind}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("url", help="URL de base de l'API (sans / final)")
    parser.add_argument("--cold-start-s", type=float, default=120, help="delai max pour que /health reponde 200 (reveil Render ~50 s)")
    parser.add_argument("--p95-ms", type=float, default=1500, help="seuil de latence p95 de /predict")
    parser.add_argument("--requests", type=int, default=30, help="nombre de requetes pour mesurer la latence")
    parser.add_argument("--max-ram-mb", type=float, default=400, help="RAM max de l'API (Render gratuit : 512 Mo)")
    parser.add_argument("--expect-commit", help="si donne, /health doit renvoyer ce commit (version attendue deployee)")
    args = parser.parse_args()
    base = args.url.rstrip("/")
    state: dict[str, Any] = {}

    def health_fast() -> str:
        deadline, started, last = time.time() + args.cold_start_s, time.time(), "aucune reponse"
        while time.time() < deadline:
            try:
                r = requests.get(f"{base}/health", timeout=10)
                if r.status_code == 200 and (not args.expect_commit or r.json().get("commit") == args.expect_commit):
                    state["health"] = r.json()
                    return f"{time.time() - started:.1f} s (limite {args.cold_start_s:.0f} s)"
                last = f"HTTP {r.status_code}, commit {r.json().get('commit') if r.ok else '?'}"
            except requests.RequestException as e:
                last = type(e).__name__
            time.sleep(3)
        raise AssertionError(f"/health n'a pas repondu 200 en {args.cold_start_s:.0f} s ({last})")

    def models_served() -> str:
        h = state["health"]
        assert h["status"] == "ok", f"statut {h['status']}, modeles en echec : {h['models_failed']}"
        assert h["models_loaded"], "aucun modele charge"
        assert not h["models_failed"], f"modeles en echec : {h['models_failed']}"
        return f"{len(h['models_loaded'])} modele(s) : {', '.join(h['models_loaded'])} (env={h['env']})"

    def load_details() -> str:
        names = [m["name"] for m in requests.get(f"{base}/models", timeout=30).json()["models"]]
        state["details"] = {n: requests.get(f"{base}/models/{n}", timeout=30).json() for n in names}
        return f"{len(names)} fiche(s) lues"

    def latency() -> str:
        slowest = 0.0
        for name, d in state["details"].items():
            inputs = {f["name"]: sample_value(f) for f in d["input_schema"]["fields"]}
            requests.post(f"{base}/models/{name}/predict", json={"inputs": inputs}, timeout=60)  # echauffement
            times = []
            for _ in range(args.requests):
                t = time.perf_counter()
                r = requests.post(f"{base}/models/{name}/predict", json={"inputs": inputs}, timeout=60)
                times.append((time.perf_counter() - t) * 1000)
                assert r.status_code == 200, f"{name} : HTTP {r.status_code} {r.text[:120]}"
            p95 = statistics.quantiles(times, n=20)[18]
            slowest = max(slowest, p95)
            state.setdefault("p95", {})[name] = p95
            assert p95 < args.p95_ms, f"{name} : p95 = {p95:.0f} ms (seuil {args.p95_ms:.0f} ms)"
        detail = ", ".join(f"{n}: {v:.0f} ms" for n, v in state["p95"].items())
        return f"p95 sur {args.requests} requetes (aller-retour reseau compris) : {detail}"

    def ram() -> str:
        # relu apres les predictions : la memoire peut grossir a l'usage
        mem = requests.get(f"{base}/health", timeout=30).json().get("memory_mb")
        if mem is None:
            raise Skip("l'API n'a pas indique sa memoire (hors Linux)")
        assert mem < args.max_ram_mb, f"{mem} Mo utilises (limite {args.max_ram_mb:.0f} Mo)"
        return f"{mem} Mo (limite {args.max_ram_mb:.0f} Mo)"

    def invalid_inputs() -> str:
        for name, d in state["details"].items():
            fields = d["input_schema"]["fields"]
            bad = [{"__inconnu__": 1}, {f["name"]: ["liste"] for f in fields}]  # aucun type n'accepte une liste
            if any(f.get("required", True) and f.get("default") is None for f in fields):
                bad.append({})  # une entree vide n'est invalide que si un champ est obligatoire et sans valeur par defaut
            for body in bad:
                r = requests.post(f"{base}/models/{name}/predict", json={"inputs": body}, timeout=30)
                assert r.status_code == 422, f"{name} : entree invalide {body!r} -> HTTP {r.status_code} (422 attendu)"
        r = requests.post(f"{base}/models/__nope__/predict", json={"inputs": {}}, timeout=30)
        assert r.status_code == 404, f"modele inconnu -> HTTP {r.status_code} (404 attendu)"
        return "422 propre sur entrees invalides, 404 sur modele inconnu, jamais de 500"

    def quality_gate() -> str:
        lines = []
        for name, d in state["details"].items():
            gate = d.get("quality_gate") or {}
            if not gate.get("metric"):
                continue
            value = d["metrics"].get(gate["metric"])
            assert value is not None, f"{name} : metrique '{gate['metric']}' absente"
            assert value >= gate.get("min", float("-inf")), f"{name} : {gate['metric']}={value} < seuil {gate['min']}"
            lines.append(f"{name}: {gate['metric']}={value} >= {gate.get('min')}")
        if not lines:
            raise Skip("aucun modele ne declare de quality_gate")
        return ", ".join(lines)

    check("/health repond 200 rapidement (cold start inclus)", health_fast)
    if "health" in state:
        check("modeles charges sans erreur", models_served)
        check("fiches modeles lisibles", load_details)
    if "details" in state:
        check("latence /predict sous le seuil (p95)", latency)
        check("RAM sous la limite Render", ram)
        check("entree invalide = erreur propre (pas de 500)", invalid_inputs)
        check("metriques au-dessus du seuil (porte qualite)", quality_gate)
    record("MANU", "rollback possible", "voir docs/acceptance_tests.md (redeploiement du commit precedent depuis Render)")

    failed = [r for r in RESULTS if r[0] == "FAIL"]
    passed = [r for r in RESULTS if r[0] == "OK"]
    print(f"\n{len(passed)} OK, {len(failed)} ECHEC(S), {len(RESULTS) - len(passed) - len(failed)} ignore(s) ou manuel(s)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
