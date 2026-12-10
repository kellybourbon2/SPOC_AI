"""Data preparation and topic extraction for ReviewLens."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

MAX_REVIEWS = 1000
MODEL_ID = "nlptown/bert-base-multilingual-uncased-sentiment"

STOP_WORDS = [
    "the", "a", "an", "and", "or", "but", "is", "are", "was", "were",
    "it", "this", "that", "to", "of", "for", "in", "on", "with", "my",
    "me", "we", "our", "you", "your", "i", "very", "not", "at", "as",
    "be", "have", "has", "had", "from", "so", "they", "them", "their",
    "le", "la", "les", "un", "une", "des", "du", "de", "et", "ou",
    "mais", "est", "sont", "etait", "ete", "ce", "cette", "ces", "pour",
    "dans", "avec", "mon", "ma", "mes", "je", "nous", "vous", "il",
    "elle", "on", "tres", "pas", "plus", "au", "aux", "en", "qui",
]


def prepare_reviews(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Validate a CSV-shaped dataframe and return non-empty reviews."""
    if "review" not in frame.columns:
        raise ValueError("Le fichier doit contenir une colonne nommée « review ».")

    if len(frame) > MAX_REVIEWS:
        raise ValueError(
            f"Le fichier contient {len(frame)} lignes ; la limite est de "
            f"{MAX_REVIEWS} avis par analyse."
        )

    cleaned = frame.copy()
    cleaned["review"] = cleaned["review"].fillna("").astype(str).str.strip()
    empty_count = int(cleaned["review"].eq("").sum())
    cleaned = cleaned.loc[cleaned["review"].ne("")].reset_index(drop=True)

    if cleaned.empty:
        raise ValueError("Aucun avis non vide n’a été trouvé dans le fichier.")

    return cleaned, empty_count


def sentiment_category(label: str) -> str:
    """Map the model's five-star label to a three-way sentiment."""
    normalized = str(label).strip().lower()
    if normalized in {"positive", "neutral", "negative"}:
        return normalized

    star = None
    for candidate in ("1", "2", "3", "4", "5"):
        if candidate in normalized:
            star = int(candidate)
            break
    if star is None and normalized.startswith("label_"):
        try:
            star = int(normalized.removeprefix("label_")) + 1
        except ValueError:
            pass
    if star is None or star not in range(1, 6):
        raise ValueError(f"Étiquette de sentiment inattendue : {label}")
    return "negative" if star <= 2 else "neutral" if star == 3 else "positive"


def run_sentiment_analysis(classifier: Any, reviews: list[str]) -> list[dict[str, Any]]:
    predictions = classifier(
        reviews,
        batch_size=8,
        truncation=True,
        max_length=512,
    )
    return [
        {
            "sentiment": sentiment_category(item["label"]),
            "rating": item["label"],
            "confidence": float(item["score"]),
        }
        for item in predictions
    ]


def extract_topics(
    reviews: list[str], max_topics: int = 5, words_per_topic: int = 5
) -> tuple[list[dict[str, Any]], list[int | None]]:
    """Discover recurring themes with TF-IDF and non-negative matrix factorization."""
    empty_assignments: list[int | None] = [None] * len(reviews)
    if len(reviews) < 3:
        return [], empty_assignments

    vectorizer = TfidfVectorizer(
        stop_words=STOP_WORDS,
        strip_accents="unicode",
        lowercase=True,
        ngram_range=(1, 2),
        max_features=1500,
        token_pattern=r"(?u)\b\w\w+\b",
    )
    try:
        matrix = vectorizer.fit_transform(reviews)
    except ValueError:
        return [], empty_assignments

    topic_count = min(max_topics, len(reviews), matrix.shape[1])
    if topic_count < 2:
        return [], empty_assignments

    model = NMF(
        n_components=topic_count,
        init="nndsvda",
        random_state=42,
        max_iter=400,
    )
    document_topics = model.fit_transform(matrix)
    terms = vectorizer.get_feature_names_out()
    topics = []
    for index, weights in enumerate(model.components_):
        top_indices = weights.argsort()[::-1][:words_per_topic]
        topics.append(
            {
                "id": index,
                "terms": [str(terms[item]) for item in top_indices],
                "count": int((document_topics.argmax(axis=1) == index).sum()),
            }
        )
    assignments = document_topics.argmax(axis=1).astype(int).tolist()
    return topics, assignments
