"""Interface Streamlit du suggesteur de tags. Lancer : streamlit run app.py
Elle appelle l'API FastAPI (variable d'environnement API_URL, par defaut http://127.0.0.1:8000)."""
import os

import pandas as pd
import requests
import streamlit as st

DEFAULT_API = os.getenv("API_URL", "http://127.0.0.1:8000")
EXAMPLES = [
    "How to read a CSV file in Python?",
    "jQuery click event not firing on dynamically added button",
    "Cannot marshal a struct that contains a union in C#",
]

st.set_page_config(page_title="Tag suggester", page_icon="🏷️", layout="wide")
st.title("🏷️ Suggestion de tags Stack Overflow")


def api_base(url):
    url = url.strip().rstrip("/")
    return url if url.startswith("http") else f"http://{url}"


with st.sidebar:
    st.header("Paramètres")
    api_url = api_base(st.text_input("URL de l'API", DEFAULT_API))
    mode = st.radio("Modèle", ["bert", "ml", "comparer les deux"], help="bert = DistilBERT fine-tuné, ml = TF-IDF + régression logistique")
    threshold = st.slider("Seuil de probabilité", 0.0, 1.0, 0.3, 0.05,
                          help="Un tag n'est gardé que si sa probabilité dépasse ce seuil. Plus bas = plus de tags, moins précis.")
    max_tags = st.slider("Nombre max de tags", 1, 10, 3)
    try:
        h = requests.get(f"{api_url}/health", timeout=5).json()
        st.success(f"API connectée : {', '.join(h['models_loaded']) or 'aucun modèle'}")
    except requests.RequestException:
        h = None
        st.error("API injoignable")


def call(path, payload):
    r = requests.post(f"{api_url}{path}", json=payload, timeout=120)
    if r.status_code != 200:
        st.error(f"Erreur {r.status_code} : {r.json().get('detail', r.text)}")
        return None
    return r.json()


def models_to_run():
    return ["bert", "ml"] if mode == "comparer les deux" else [mode]


tab1, tab2 = st.tabs(["Une question", "Plusieurs questions"])

with tab1:
    ex = st.selectbox("Exemples", [""] + EXAMPLES)
    title = st.text_input("Titre de la question", value=ex, placeholder="How to ...")
    if st.button("Suggérer des tags", type="primary", disabled=not title.strip()):
        cols = st.columns(len(models_to_run()))
        for col, m in zip(cols, models_to_run()):
            res = call("/predict", {"title": title, "model": m, "threshold": threshold, "max_tags": max_tags})
            if res:
                with col:
                    st.subheader(m.upper())
                    st.write(" ".join(f"`{t}`" for t in res["tags"]))
                    st.bar_chart(pd.DataFrame({"probabilité": res["probabilities"]}, index=res["tags"]))

with tab2:
    text = st.text_area("Une question par ligne (64 max)", height=180, value="\n".join(EXAMPLES))
    up = st.file_uploader("ou un CSV avec une colonne `title`", type="csv")
    titles = [t.strip() for t in text.splitlines() if t.strip()]
    if up is not None:
        df_up = pd.read_csv(up)
        if "title" in df_up:
            titles = df_up["title"].dropna().astype(str).tolist()
        else:
            st.error("Colonne `title` introuvable")
    titles = titles[:64]
    st.caption(f"{len(titles)} question(s)")
    if st.button("Prédire le lot", type="primary", disabled=not titles):
        out = pd.DataFrame({"title": titles})
        for m in models_to_run():
            res = call("/predict/batch", {"titles": titles, "model": m, "threshold": threshold, "max_tags": max_tags})
            if res:
                out[f"tags_{m}"] = [", ".join(f"{t} ({p:.2f})" for t, p in zip(r["tags"], r["probabilities"])) for r in res]
        st.dataframe(out, width="stretch")
        st.download_button("Télécharger en CSV", out.to_csv(index=False).encode("utf-8"), "predictions.csv", "text/csv")