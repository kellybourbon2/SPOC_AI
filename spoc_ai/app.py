from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from reviewlens import (
    MODEL_ID,
    extract_topics,
    prepare_reviews,
    run_sentiment_analysis,
)

st.set_page_config(page_title="ReviewLens", page_icon="🔎", layout="wide")

SAMPLE_PATH = Path(__file__).parent / "data" / "sample_reviews.csv"
SENTIMENT_LABELS = {
    "positive": "Positif",
    "neutral": "Neutre",
    "negative": "Négatif",
}
SENTIMENT_COLORS = {
    "Positif": "#2e8b57",
    "Neutre": "#e6a700",
    "Négatif": "#d9534f",
}


@st.cache_resource(show_spinner=False)
def load_sentiment_model():
    from transformers import pipeline

    return pipeline(
        "sentiment-analysis",
        model=MODEL_ID,
        tokenizer=MODEL_ID,
        device=-1,
    )


st.title("🔎 ReviewLens")
st.markdown(
    "Transformez des avis clients en signaux exploitables : "
    "**sentiment**, **thèmes récurrents** et **exemples à examiner**."
)
st.caption(
    "Les avis sont analysés localement. Le modèle multilingue est téléchargé "
    "de Hugging Face lors de sa première utilisation."
)

with st.sidebar:
    st.header("Données")
    data_source = st.radio(
        "Choisir les avis à analyser",
        ("Exemple intégré", "Importer un CSV"),
    )
    uploaded_file = None
    if data_source == "Importer un CSV":
        uploaded_file = st.file_uploader("Fichier CSV", type=["csv"])
        st.caption("Le fichier doit contenir une colonne `review`.")
    st.divider()
    st.caption("Maximum : 1 000 avis par analyse.")
    st.caption("Les avis d’exemple sont synthétiques.")

frame = None
if data_source == "Exemple intégré":
    frame = pd.read_csv(SAMPLE_PATH)
elif uploaded_file is not None:
    try:
        frame = pd.read_csv(uploaded_file)
    except (
        UnicodeDecodeError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
    ) as error:
        st.error(f"Lecture du CSV impossible : {error}")

if frame is None:
    st.info("Choisissez l’exemple intégré ou importez un fichier CSV pour commencer.")
    st.stop()

try:
    reviews_frame, empty_count = prepare_reviews(frame)
except ValueError as error:
    st.error(str(error))
    st.stop()

if empty_count:
    st.warning(f"{empty_count} ligne(s) vide(s) ignorée(s).")
st.write(f"**{len(reviews_frame)} avis prêts à être analysés.**")

if st.button("Analyser les avis", type="primary"):
    with st.spinner("Chargement du modèle et analyse des avis…"):
        try:
            classifier = load_sentiment_model()
            results = run_sentiment_analysis(
                classifier, reviews_frame["review"].tolist()
            )
        except ImportError as error:
            st.error(
                "Le modèle nécessite PyTorch et Transformers. "
                "Installez les dépendances avec `pip install -r requirements.txt`."
            )
            st.code(str(error))
            st.stop()
        except OSError as error:
            st.error(
                "Impossible de charger le modèle depuis Hugging Face. "
                "Vérifiez votre connexion, puis relancez l’analyse."
            )
            st.code(str(error))
            st.stop()

    result_frame = reviews_frame.copy()
    result_frame["sentiment"] = [
        SENTIMENT_LABELS[item["sentiment"]] for item in results
    ]
    result_frame["note prédite"] = [item["rating"] for item in results]
    result_frame["confiance modèle"] = [
        round(item["confidence"], 3) for item in results
    ]
    topics, assignments = extract_topics(result_frame["review"].tolist())
    result_frame["thème"] = [
        f"Thème {topic_id + 1}" if topic_id is not None else "Non attribué"
        for topic_id in assignments
    ]
    st.session_state["reviewlens_results"] = result_frame
    st.session_state["reviewlens_topics"] = topics

result_frame = st.session_state.get("reviewlens_results")
if result_frame is not None:
    st.subheader("Résultats")
    positive = int((result_frame["sentiment"] == "Positif").sum())
    neutral = int((result_frame["sentiment"] == "Neutre").sum())
    negative = int((result_frame["sentiment"] == "Négatif").sum())

    first, second, third, fourth = st.columns(4)
    first.metric("Avis analysés", len(result_frame))
    second.metric("Positifs", positive)
    third.metric("Neutres", neutral)
    fourth.metric("Négatifs", negative)

    left, right = st.columns([1, 1])
    with left:
        counts = (
            result_frame["sentiment"]
            .value_counts()
            .rename_axis("Sentiment")
            .reset_index(name="Nombre d’avis")
        )
        chart = px.pie(
            counts,
            names="Sentiment",
            values="Nombre d’avis",
            color="Sentiment",
            color_discrete_map=SENTIMENT_COLORS,
            hole=0.45,
        )
        chart.update_layout(margin=dict(t=20, b=20, l=20, r=20), legend_title=None)
        st.plotly_chart(chart, use_container_width=True)
    with right:
        st.markdown("#### Thèmes récurrents")
        topics = st.session_state.get("reviewlens_topics", [])
        if topics:
            for topic in topics:
                terms = " · ".join(topic["terms"])
                st.markdown(
                    f"**Thème {topic['id'] + 1}** — {terms}  \n"
                    f"{topic['count']} avis les plus proches"
                )
        else:
            st.info(
                "Pas assez de vocabulaire commun pour extraire des thèmes. "
                "Essayez un lot d’avis plus varié."
            )

    st.markdown("#### Avis classés")
    st.dataframe(
        result_frame,
        use_container_width=True,
        hide_index=True,
    )
    st.download_button(
        "Télécharger les résultats (CSV)",
        data=result_frame.to_csv(index=False).encode("utf-8-sig"),
        file_name="reviewlens_results.csv",
        mime="text/csv",
    )
    st.caption(
        "Les thèmes sont des regroupements exploratoires, pas des catégories "
        "validées. Une prédiction de sentiment n’est pas une certitude."
    )
