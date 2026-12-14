"""Interface du suggesteur de tags. Lancer : streamlit run app.py
Elle interroge l'API FastAPI (variable API_URL, par defaut http://127.0.0.1:8000)."""
import html
import os
import time

import pandas as pd
import requests
import streamlit as st

DEFAULT_API = os.getenv("API_URL", "http://127.0.0.1:8000")
LABELS = {"bert": "DistilBERT", "ml": "TF-IDF + régression"}

st.set_page_config(page_title="Quel tag ?", layout="centered", initial_sidebar_state="collapsed")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,700&family=IBM+Plex+Mono:wght@400;500&display=swap');
html, body, [class*="css"], .stMarkdown, p, label { font-family: 'Fraunces', Georgia, serif; }
h1, h2, h3 { font-family: 'Fraunces', Georgia, serif !important; letter-spacing: -0.02em; }
.block-container { padding-top: 2.5rem; max-width: 780px; }
header[data-testid="stHeader"] { background: transparent; }
.kicker { font-family: 'IBM Plex Mono', monospace; font-size: .75rem; letter-spacing: .14em;
          text-transform: uppercase; color: #8a6d4b; margin-bottom: .2rem; }
.lede { font-size: 1.12rem; color: #4a4036; margin: .2rem 0 1.4rem; line-height: 1.5; }
.rule { border: 0; border-top: 2px solid #221d17; margin: 1.4rem 0 1rem; }
.card { background: #fbf8f1; border: 1.5px solid #221d17; border-radius: 3px; padding: 1rem 1.2rem 1.1rem;
        box-shadow: 4px 4px 0 #221d17; margin-bottom: 1.2rem; }
.card h4 { margin: 0 0 .7rem; font-family: 'IBM Plex Mono', monospace; font-size: .8rem; font-weight: 500;
           letter-spacing: .08em; text-transform: uppercase; color: #8a6d4b; }
.row { display: flex; align-items: center; gap: .8rem; margin: .45rem 0; }
.tag { font-family: 'IBM Plex Mono', monospace; font-size: .95rem; background: #221d17; color: #f5efe3;
       padding: .12rem .55rem; border-radius: 2px; min-width: 5.5rem; text-align: center; }
.bar { flex: 1; height: 8px; background: #e3d8c2; border-radius: 1px; }
.bar > span { display: block; height: 100%; background: #c2410c; border-radius: 1px; }
.pct { font-family: 'IBM Plex Mono', monospace; font-size: .85rem; width: 3rem; text-align: right; }
.accord { font-style: italic; color: #4a4036; margin: -.3rem 0 1rem; }
.hist { font-family: 'IBM Plex Mono', monospace; font-size: .82rem; color: #4a4036; margin: .15rem 0; }
div[data-testid="stButton"] button { border-radius: 2px; border: 1.5px solid #221d17; font-family: 'IBM Plex Mono', monospace; }
div[data-testid="stFormSubmitButton"] button { background: #c2410c; color: #fbf8f1; border-color: #221d17; }
</style>
""",
    unsafe_allow_html=True,
)


def api_base(url):
    url = url.strip().rstrip("/")
    return url if url.startswith("http") else f"http://{url}"


@st.cache_data(ttl=60, show_spinner="Réveil de l'API, ça peut prendre une minute...")
def available_models(url):
    """Modeles reellement charges par l'API (None si elle est injoignable)."""
    try:
        return requests.get(f"{url}/health", timeout=90).json()["models_loaded"]
    except (requests.RequestException, ValueError, KeyError):
        return None


with st.sidebar:
    st.subheader("Réglages")
    api_url = api_base(st.text_input("Adresse de l'API", DEFAULT_API))
    loaded = available_models(api_url)
    if loaded is None:
        st.caption("API injoignable pour l'instant, réessaie dans une minute.")
        loaded = []
    options = [m for m in ("bert", "ml") if m in loaded] + (["les deux"] if len(loaded) == 2 else [])
    mode = st.radio("Modèle", options or ["bert"], help="bert : DistilBERT affiné. ml : TF-IDF + régression logistique.")
    threshold = st.slider("Seuil de confiance", 0.0, 1.0, 0.3, 0.05,
                          help="Un tag n'est proposé que si le modèle est sûr à plus de ce pourcentage. "
                               "En dessous de 0,2 on obtient plus de tags, mais plus d'erreurs.")
    max_tags = st.slider("Tags au maximum", 1, 10, 3)
    if loaded:
        st.caption("API en ligne : " + ", ".join(loaded))


def call(path, payload):
    try:
        r = requests.post(f"{api_url}{path}", json=payload, timeout=120)
    except requests.RequestException:
        st.error("Impossible de joindre l'API. Si elle était en veille, patiente une minute puis relance.")
        return None
    if r.status_code != 200:
        st.error(f"L'API a refusé la requête ({r.status_code}) : {r.json().get('detail', r.text)}")
        return None
    return r.json()


def models_to_run():
    return ["bert", "ml"] if mode == "les deux" else [mode]


def card(name, tags, probs):
    rows = "".join(
        f'<div class="row"><span class="tag">{html.escape(t)}</span>'
        f'<div class="bar"><span style="width:{p * 100:.0f}%"></span></div>'
        f'<span class="pct">{p * 100:.0f} %</span></div>'
        for t, p in zip(tags, probs)
    )
    st.markdown(f'<div class="card"><h4>{html.escape(name)}</h4>{rows}</div>', unsafe_allow_html=True)


st.markdown('<div class="kicker">Stack Overflow · étiquetage</div>', unsafe_allow_html=True)
st.title("Quel tag pour cette question ?")
st.markdown(
    '<p class="lede">Colle le titre d\'une question. Le modèle dit quels tags un habitué du site aurait mis, '
    "et à quel point il en est sûr.</p>",
    unsafe_allow_html=True,
)

tab_predict, tab_data = st.tabs(["Prédire", "Nouvelles données"])

with tab_predict:
    title = st.text_input("Titre de la question", placeholder="How to read a CSV file in Python?")
    go = st.button("Proposer des tags", type="primary", disabled=not title.strip())

    if go:
        for m in models_to_run():
            res = call("/predict", {"title": title.strip(), "model": m, "threshold": threshold, "max_tags": max_tags})
            if res:
                card(LABELS[m], res["tags"], res["probabilities"])


# ---------------------------------------------------------------- nouvelles données
def admin(method, path, **kw):
    """Appel d'administration. Renvoie (json, None) ou (None, message d'erreur)."""
    try:
        r = requests.request(method, f"{api_url}{path}", headers={"X-Admin-Token": st.session_state.get("token", "")},
                             timeout=120, **kw)
    except requests.RequestException:
        return None, "Impossible de joindre l'API."
    if r.status_code != 200:
        try:
            return None, str(r.json().get("detail", r.text))
        except ValueError:
            return None, r.text
    return r.json(), None


def flash(data, err, ok_message):
    st.session_state.flash = ("error", err) if err else ("success", ok_message(data))


def save_file():
    up = st.session_state.get("csv")
    if up is None:
        return
    data, err = admin("POST", "/admin/datasets", data=up.getvalue())
    flash(data, err, lambda d: f"Fichier enregistré : {d['posts']} questions, {d['usable_tags']} tags exploitables.")
    if data:
        st.session_state.dataset_id = data["id"]


def start_training():
    data, err = admin("POST", "/admin/train", json={"dataset_id": st.session_state.dataset_id})
    flash(data, err, lambda d: "Entraînement lancé.")


def start_fetch():
    data, err = admin("POST", "/admin/fetch", json={"count": st.session_state.fetch_count})
    flash(data, err, lambda d: "Récupération lancée.")


def promote(key):
    version = st.session_state[key]
    data, err = admin("POST", f"/admin/models/{version}/activate")
    flash(data, err, lambda d: f"Le modèle {version} est maintenant en production.")


with tab_data:
    st.markdown(
        "Ajoute des données, soit en récupérant de nouvelles questions sur Stack Overflow, soit avec ton propre CSV "
        "(colonnes `post_id`, `title`, `tag_name`). Un nouveau modèle ML est entraîné et enregistré comme une version. "
        "Les visiteurs continuent d'utiliser l'ancien modèle tant que tu ne mets pas la nouvelle version en production."
    )
    st.text_input("Jeton d'administration", type="password", key="token",
                  help="Le même que la variable ADMIN_TOKEN du serveur de l'API. Il n'est jamais pré-rempli : la page est publique.")
    msg = st.session_state.pop("flash", None)
    if msg:
        getattr(st, msg[0])(msg[1])

    if not st.session_state.get("token"):
        st.info("Renseigne le jeton pour utiliser cette partie.")
    else:
        job, _ = admin("GET", "/admin/train/status")
        running = bool(job) and job["state"] == "running"

        st.markdown("**1. Ajouter des données**")
        st.markdown("*Depuis Stack Overflow* : récupère les dernières questions par l'API officielle, les ajoute à tout ce "
                    "qu'on a déjà, puis **réentraîne le modèle sur l'ensemble**.")
        c1, c2 = st.columns([1, 2])
        c1.number_input("Nombre de questions", 10, 1000, 300, step=50, key="fetch_count", label_visibility="collapsed")
        c2.button("Récupérer et réentraîner", on_click=start_fetch, type="primary", disabled=running)
        info, _ = admin("GET", "/admin/fetch/info")
        if info and info["fetched_posts"]:
            st.caption(f"Déjà récupérées : {info['fetched_posts']} questions. La prochaine récupération reprend juste après la dernière.")
        st.markdown("*Ou avec ton fichier* (CSV) :")
        st.file_uploader("Fichier CSV", type="csv", key="csv", label_visibility="collapsed")
        st.button("Enregistrer le fichier", on_click=save_file, disabled=st.session_state.get("csv") is None)

        st.markdown("**2. Entraînement**")
        datasets, err = admin("GET", "/admin/datasets")
        if err:
            st.error(err)
        elif datasets:
            by_id = {d["id"]: d for d in datasets}
            st.selectbox("Entraîner sur un jeu enregistré", list(by_id), key="dataset_id",
                         format_func=lambda i: f"{i}  ·  {by_id[i]['posts']} questions, {by_id[i]['usable_tags']} tags"
                                               + ("  ·  Stack Overflow" if by_id[i].get("source") == "stackexchange" else ""))
            st.button("Entraîner un nouveau modèle", on_click=start_training, disabled=running)
        if running:
            st.info("Récupération des questions sur Stack Overflow..." if job.get("phase") == "fetch"
                    else "Entraînement en cours, quelques dizaines de secondes...")
        elif job and job["state"] == "failed":
            st.error(f"La tâche a échoué : {job['error']}")
        elif job and job["state"] == "done":
            r = job["result"]
            got = f" ({job['fetched']} nouvelles questions récupérées)" if job.get("fetched") else ""
            st.caption(f"Dernier modèle entraîné : {r['id']}{got}")
            m1, m2 = st.columns(2)
            m1.metric("F1 (test)", f"{r['f1_micro']:.2f}")
            m2.metric("Précision du 1er tag", f"{r['precision_at_1']:.2f}")

        st.markdown("**3. Mettre en production**")
        listing, err = admin("GET", "/admin/models")
        if listing:
            rows = pd.DataFrame(listing["versions"])
            rows.insert(0, "en production", rows["id"].eq(listing["active"]).map({True: "●", False: ""}))
            st.dataframe(rows.reindex(columns=["en production", "id", "f1_micro", "precision_at_1", "posts", "dataset_id"]),
                         hide_index=True, width="stretch")
            vkey = f"version_{len(listing['versions'])}"  # nouvelle liste -> le menu repart sur la version la plus recente
            st.selectbox("Version", [v["id"] for v in listing["versions"]], key=vkey)
            st.button("Mettre cette version en production", on_click=promote, args=(vkey,),
                      disabled=st.session_state.get(vkey, listing["versions"][0]["id"]) == listing["active"])
            st.caption("Choisir `baseline` revient au modèle livré avec le dépôt (retour arrière). "
                       "Attention : les scores de deux jeux de données différents ne sont pas directement comparables.")
        if running:
            time.sleep(2)
            st.rerun()