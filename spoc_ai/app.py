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
    "positive": "Positive",
    "neutral": "Neutral",
    "negative": "Negative",
}
SENTIMENT_COLORS = {
    "Positive": "#2e8b57",
    "Neutral": "#e6a700",
    "Negative": "#d9534f",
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
    "Turn customer reviews into actionable signals: "
    "**sentiment**, **recurring topics**, and **examples to review**."
)
st.caption(
    "Reviews are analyzed locally. The multilingual model is downloaded from "
    "Hugging Face the first time it is used."
)

with st.sidebar:
    st.header("Data")
    data_source = st.radio(
        "Choose reviews to analyze",
        ("Sample data", "Upload a CSV"),
    )
    uploaded_file = None
    if data_source == "Upload a CSV":
        uploaded_file = st.file_uploader("CSV file", type=["csv"])
        st.caption("The file must contain a `review` column.")
    st.divider()
    st.caption("Maximum: 1,000 reviews per analysis.")
    st.caption("Sample reviews are synthetic.")

frame = None
if data_source == "Sample data":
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
    st.info("Choose the sample data or upload a CSV file to get started.")
    st.stop()

try:
    reviews_frame, empty_count = prepare_reviews(frame)
except ValueError as error:
    st.error(str(error))
    st.stop()

if empty_count:
    st.warning(f"{empty_count} blank row(s) skipped.")
st.write(f"**{len(reviews_frame)} reviews ready to analyze.**")

if st.button("Analyze reviews", type="primary"):
    with st.spinner("Loading the model and analyzing reviews…"):
        try:
            classifier = load_sentiment_model()
            results = run_sentiment_analysis(
                classifier, reviews_frame["review"].tolist()
            )
        except ImportError as error:
            st.error(
                "The model requires PyTorch and Transformers. "
                "Install dependencies with `pip install -r requirements.txt`."
            )
            st.code(str(error))
            st.stop()
        except OSError as error:
            st.error(
                "Could not load the model from Hugging Face. "
                "Check your connection and try the analysis again."
            )
            st.code(str(error))
            st.stop()

    result_frame = reviews_frame.copy()
    result_frame["sentiment"] = [
        SENTIMENT_LABELS[item["sentiment"]] for item in results
    ]
    result_frame["predicted rating"] = [item["rating"] for item in results]
    result_frame["model confidence"] = [
        round(item["confidence"], 3) for item in results
    ]
    topics, assignments = extract_topics(result_frame["review"].tolist())
    result_frame["topic"] = [
        f"Topic {topic_id + 1}" if topic_id is not None else "Unassigned"
        for topic_id in assignments
    ]
    st.session_state["reviewlens_results"] = result_frame
    st.session_state["reviewlens_topics"] = topics

result_frame = st.session_state.get("reviewlens_results")
if result_frame is not None:
    st.subheader("Results")
    positive = int((result_frame["sentiment"] == "Positive").sum())
    neutral = int((result_frame["sentiment"] == "Neutral").sum())
    negative = int((result_frame["sentiment"] == "Negative").sum())

    first, second, third, fourth = st.columns(4)
    first.metric("Reviews analyzed", len(result_frame))
    second.metric("Positive", positive)
    third.metric("Neutral", neutral)
    fourth.metric("Negative", negative)

    left, right = st.columns([1, 1])
    with left:
        counts = (
            result_frame["sentiment"]
            .value_counts()
            .rename_axis("Sentiment")
            .reset_index(name="Review count")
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
        st.markdown("#### Recurring topics")
        topics = st.session_state.get("reviewlens_topics", [])
        if topics:
            for topic in topics:
                terms = " · ".join(topic["terms"])
                st.markdown(
                    f"**Topic {topic['id'] + 1}** — {terms}  \n"
                    f"{topic['count']} closest reviews"
                )
        else:
            st.info(
                "Not enough shared vocabulary to identify topics. "
                "Try a more varied set of reviews."
            )

    st.markdown("#### Classified reviews")
    st.dataframe(
        result_frame,
        use_container_width=True,
        hide_index=True,
    )
    st.download_button(
        "Download results (CSV)",
        data=result_frame.to_csv(index=False).encode("utf-8-sig"),
        file_name="reviewlens_results.csv",
        mime="text/csv",
    )
    st.caption(
        "Topics are exploratory groupings, not validated categories. "
        "A sentiment prediction is not a certainty."
    )
