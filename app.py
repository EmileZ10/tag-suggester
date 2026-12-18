"""Interface generique. Lancer : API_URL=http://127.0.0.1:8000 streamlit run app.py

Rien n'est code en dur sur les modeles : liste, formulaire, reglages, labels et metriques viennent tous de l'API
(GET /health, /models, /models/{name}). Un nouveau modele depose dans models/ apparait donc tout seul.
"""
import html
import os
from typing import Any

import requests
import streamlit as st

from form_spec import Widget, build_payload, field_widgets, format_metric, missing_required, param_widgets

API_URL = (os.getenv("API_URL") or "").rstrip("/")
CACHE_SECONDS = 10  # un changement cote API (nouveau modele, variable d'environnement) apparait ici en <= 10 s
COLD_START_TIMEOUT = 90  # Render gratuit endort l'API : le premier appel peut prendre ~1 minute

st.set_page_config(page_title="Essayer un modèle", layout="centered")
st.markdown(
    """
<style>
.block-container { max-width: 800px; padding-top: 2.2rem; }
.kicker { font-family: ui-monospace, monospace; font-size: .75rem; letter-spacing: .12em; text-transform: uppercase; color: #8a6d4b; }
.env { display:inline-block; padding: .05rem .5rem; border-radius: 2px; background:#221d17; color:#f5efe3; margin-right:.5rem; }
.env.preprod { background:#c2410c; } .env.prod { background:#1d6b3a; }
.card { background:#fbf8f1; border:1.5px solid #221d17; border-radius:3px; padding:.9rem 1.1rem 1rem; box-shadow:4px 4px 0 #221d17; margin:1rem 0; }
.card h4 { margin:0 0 .6rem; font-family: ui-monospace, monospace; font-size:.8rem; letter-spacing:.08em; text-transform:uppercase; color:#8a6d4b; }
.row { display:flex; align-items:center; gap:.8rem; margin:.4rem 0; }
.lab { font-family: ui-monospace, monospace; background:#221d17; color:#f5efe3; padding:.1rem .55rem; border-radius:2px; min-width:6rem; text-align:center; }
.bar { flex:1; height:8px; background:#e3d8c2; } .bar > span { display:block; height:100%; background:#c2410c; }
.pct { font-family: ui-monospace, monospace; width:3.2rem; text-align:right; }
</style>
""",
    unsafe_allow_html=True,
)


class ApiError(Exception):
    """Reponse d'erreur de l'API, avec un message deja lisible."""


def _call(method: str, path: str, **kwargs: Any) -> Any:
    try:
        r = requests.request(method, f"{API_URL}{path}", timeout=COLD_START_TIMEOUT, **kwargs)
    except requests.RequestException as e:
        raise ApiError("API injoignable. Si elle était en veille, patiente une minute puis actualise.") from e
    if r.status_code != 200:
        is_json = r.headers.get("content-type", "").startswith("application/json")
        detail = r.json().get("detail", r.text) if is_json else r.text
        raise ApiError("\n".join(f"- {d}" for d in detail) if isinstance(detail, list) else str(detail))
    return r.json()


@st.cache_data(ttl=CACHE_SECONDS, show_spinner="Connexion à l'API (réveil possible, ~1 min)...")
def get_health() -> dict:
    return _call("GET", "/health")


@st.cache_data(ttl=CACHE_SECONDS)
def get_models() -> dict:
    return _call("GET", "/models")


@st.cache_data(ttl=CACHE_SECONDS)
def get_details(name: str) -> dict:
    return _call("GET", f"/models/{name}")


def render_widget(w: Widget, key: str) -> Any:
    if w.kind == "textarea":
        return st.text_area(w.label, key=key, help=w.help, height=110)
    if w.kind in ("float", "int"):
        cast = int if w.kind == "int" else float
        step = w.step or (1 if w.kind == "int" else None)
        low = cast(w.min) if w.min is not None else None
        value = cast(w.default) if w.default is not None else (low if low is not None else cast(0))
        return st.number_input(w.label, key=key, help=w.help, min_value=low,
                               max_value=cast(w.max) if w.max is not None else None,
                               value=value, step=cast(step) if step else None)
    if w.kind == "select":
        index = w.options.index(w.default) if w.default in w.options else 0
        return st.selectbox(w.label, w.options, index=index, key=key, help=w.help)
    if w.kind == "file":
        up = st.file_uploader(w.label, type=["png", "jpg", "jpeg"], key=key, help=w.help)
        if up is not None:
            st.image(up, width=240)
        return up.getvalue() if up is not None else None
    raise ValueError(w.kind)


def render_result(res: dict) -> None:
    rows = "".join(
        f'<div class="row"><span class="lab">{html.escape(str(r["label"]))}</span>'
        f'<div class="bar"><span style="width:{r["score"] * 100:.0f}%"></span></div>'
        f'<span class="pct">{r["score"] * 100:.0f} %</span></div>'
        for r in res["prediction"]
    )
    title = html.escape(f'{res["model"]} · v{res["version"]} · {res["latency_ms"]} ms')
    st.markdown(f'<div class="card"><h4>{title}</h4>{rows}</div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ page

if not API_URL:
    st.error("La variable d'environnement API_URL n'est pas définie : indique l'adresse de l'API.")
    st.stop()

try:
    health, catalog = get_health(), get_models()
except ApiError as e:
    st.error(str(e))
    if st.button("Actualiser"):
        st.cache_data.clear()
        st.rerun()
    st.stop()

env = html.escape(str(health.get("env", "?")))
commit = f" · {html.escape(str(health['commit'])[:7])}" if health.get("commit") else ""
st.markdown(f'<div class="kicker"><span class="env {env}">{env}</span>API{commit}</div>', unsafe_allow_html=True)
st.title("Essayer un modèle")

if not catalog["models"]:
    st.warning("L'API ne sert aucun modèle pour le moment.")
    for failed, why in health.get("models_failed", {}).items():
        st.caption(f"{failed} : {why}")
    st.stop()

by_name = {m["name"]: m for m in catalog["models"]}
names = list(by_name)
default_index = names.index(catalog["default_model"]) if catalog["default_model"] in names else 0
name = st.selectbox("Modèle", names, index=default_index,
                    format_func=lambda n: f'{n} (v{by_name[n]["version"]}, {by_name[n]["framework"]})')
details = get_details(name)

if details["description"]:
    st.write(details["description"])
with st.expander("Métriques et données d'entraînement", expanded=False):
    if details["metrics"]:
        cols = st.columns(min(len(details["metrics"]), 4))
        for i, (key, value) in enumerate(details["metrics"].items()):
            cols[i % len(cols)].metric(key, format_metric(value))
    trained = details["trained_on"]
    st.caption(f'Entraîné le {trained["date"][:10]} sur {trained["dataset"]}'
               + (f' ({trained["rows"]} lignes)' if trained.get("rows") else "")
               + f' · {len(details["labels"])} labels')
    st.caption("Labels : " + ", ".join(details["labels"][:60]) + (" …" if len(details["labels"]) > 60 else ""))

widgets = field_widgets(details["input_schema"]["fields"])
settings_widgets = param_widgets(details["parameters"])

with st.form(key=f"form:{name}"):
    values = {w.name: render_widget(w, f"{name}:{w.name}") for w in widgets}
    params: dict[str, Any] = {}
    if settings_widgets:
        with st.expander("Réglages", expanded=True):
            params = {w.name: render_widget(w, f"{name}:param:{w.name}") for w in settings_widgets}
    submitted = st.form_submit_button("Prédire", type="primary")

if submitted:
    missing = missing_required(widgets, values)
    if missing:
        st.warning("Champ obligatoire : " + ", ".join(missing))
    else:
        try:
            result = _call("POST", f"/models/{name}/predict",
                           json={"inputs": build_payload(widgets, values), "params": build_payload(settings_widgets, params)})
            render_result(result)
        except ApiError as e:
            st.error(f"L'API a refusé la requête :\n{e}")

if st.sidebar.button("Actualiser la liste des modèles"):
    st.cache_data.clear()
    st.rerun()
