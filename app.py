"""Interface du suggesteur de tags. Lancer : streamlit run app.py
Elle interroge l'API FastAPI (variable API_URL, par defaut http://127.0.0.1:8000)."""
import html
import os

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

title = st.text_input("Titre de la question", placeholder="How to read a CSV file in Python?")
go = st.button("Proposer des tags", type="primary", disabled=not title.strip())

if go:
    for m in models_to_run():
        res = call("/predict", {"title": title.strip(), "model": m, "threshold": threshold, "max_tags": max_tags})
        if res:
            card(LABELS[m], res["tags"], res["probabilities"])