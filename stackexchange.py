"""Recuperation de questions Stack Overflow via l'API publique Stack Exchange (v2.3).

Sans cle, l'API autorise 300 requetes par jour et par adresse IP, 100 questions par requete.
Une cle gratuite (variable STACKEXCHANGE_KEY, https://stackapps.com) monte a 10 000 requetes par jour.
Le contenu est sous licence CC BY-SA 4.0 : il faut citer Stack Overflow si on le republie.
"""
import gzip
import html
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

API_URL = "https://api.stackexchange.com/2.3/questions"
PAGE_SIZE = 100
MAX_QUESTIONS = 1000  # 10 requetes au plus par recuperation : on protege le quota de 300 par jour
MAX_BACKOFF = 30  # l'API peut demander d'attendre ; on n'attend jamais plus que ca


class FetchError(Exception):
    """Erreur lisible a afficher a l'utilisateur."""


def _get_json(params):
    url = f"{API_URL}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"Accept-Encoding": "gzip", "User-Agent": "tag-suggester-course-project"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            raw = r.read()
            gzipped = r.headers.get("Content-Encoding") == "gzip"
    except urllib.error.HTTPError as e:
        # les erreurs de l'API (quota, trop de requetes...) arrivent avec un corps JSON explicatif
        try:
            body = e.read()
            body = json.loads(gzip.decompress(body) if body[:2] == b"\x1f\x8b" else body)
            raise FetchError(f"Stack Exchange a refuse la requete : {body.get('error_message', e.reason)}") from e
        except (ValueError, OSError):
            raise FetchError(f"Stack Exchange a repondu {e.code}.") from e
    except (urllib.error.URLError, TimeoutError) as e:
        raise FetchError(f"Impossible de joindre Stack Exchange : {getattr(e, 'reason', e)}") from e
    return json.loads(gzip.decompress(raw) if gzipped else raw)


def fetch_questions(count, after=None):
    """Renvoie (liste de questions, plus recent creation_date vu).

    - Premiere fois (after=None) : les `count` questions les plus recentes.
    - Ensuite : les `count` questions posees juste apres `after`, dans l'ordre, sans trou
      (un tri du plus recent au plus ancien laisserait des trous si plus de `count` questions sont arrivees).
    Chaque question : {"post_id", "title", "tags", "creation_date"}.
    """
    count = max(1, min(int(count), MAX_QUESTIONS))
    params = {"site": "stackoverflow", "sort": "creation", "pagesize": PAGE_SIZE}
    if os.getenv("STACKEXCHANGE_KEY"):
        params["key"] = os.environ["STACKEXCHANGE_KEY"]
    if after is None:
        params["order"] = "desc"
    else:
        params.update(order="asc", fromdate=int(after) + 1)

    questions, page = [], 1
    while len(questions) < count:
        data = _get_json({**params, "page": page})
        if "error_id" in data:
            raise FetchError(f"Stack Exchange : {data.get('error_message', data['error_id'])}")
        for item in data.get("items", []):
            if item.get("tags"):
                questions.append({
                    "post_id": item["question_id"],
                    "title": html.unescape(item["title"]),  # l'API renvoie des entites HTML (&#39; ...)
                    "tags": item["tags"],
                    "creation_date": item["creation_date"],
                })
        if data.get("quota_remaining", 1) <= 0:
            raise FetchError("Quota Stack Exchange epuise pour aujourd'hui (300 requetes sans cle).")
        if not data.get("has_more") or page >= MAX_QUESTIONS // PAGE_SIZE + 2:
            break
        if data.get("backoff"):
            time.sleep(min(int(data["backoff"]), MAX_BACKOFF))  # consigne de l'API : ne pas insister
        page += 1
    questions = questions[:count]
    newest = max((q["creation_date"] for q in questions), default=after)
    return questions, newest
