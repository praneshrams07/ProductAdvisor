from __future__ import annotations

from typing import Dict, List

import spacy


_NEED_KEYWORDS = {
    "photography": {"camera", "photo", "video", "zoom"},
    "travel": {"battery", "lightweight", "durable"},
    "gaming": {"performance", "heat", "lag"},
}


def _load_model():
    """Load the spaCy English model, downloading if missing."""
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        from spacy.cli import download

        download("en_core_web_sm")
        return spacy.load("en_core_web_sm")


def detect_need(user_query: str) -> Dict[str, List[str]]:
    """
    Detect the user need based on query terms and return related keywords.
    """
    if not user_query:
        return {"needs": [], "keywords": []}

    query = user_query.lower()

    needs: List[str] = []
    keywords_out: List[str] = []

    for need, keywords in _NEED_KEYWORDS.items():
        if any(k in query for k in keywords):
            needs.append(need)
            keywords_out.extend(sorted(keywords))

    return {"needs": needs, "keywords": sorted(set(keywords_out))}


def extract_query_keywords(query: str) -> List[str]:
    """
    Extract meaningful nouns and adjectives from a query using spaCy.

    Example: "good for oily skin" -> ["oily", "skin"]
    """
    if not query:
        return []

    nlp = _load_model()
    doc = nlp(query)

    keywords: List[str] = []
    for token in doc:
        if token.is_stop or token.is_punct:
            continue
        if token.pos_ in {"NOUN", "PROPN", "ADJ"}:
            keywords.append(token.lemma_.lower())

    # Preserve order while de-duplicating
    seen = set()
    ordered = []
    for k in keywords:
        if k not in seen:
            seen.add(k)
            ordered.append(k)
    return ordered


def filter_reviews_by_need(reviews: List[str], keywords: List[str]) -> List[str]:
    """
    Filter reviews containing any of the given keywords (case-insensitive).
    """
    if not reviews or not keywords:
        return []

    lower_keywords = [k.lower() for k in keywords]
    filtered: List[str] = []

    for text in reviews:
        if text is None:
            continue
        text_str = str(text)
        text_lower = text_str.lower()
        if any(k in text_lower for k in lower_keywords):
            filtered.append(text_str)

    return filtered


def filter_reviews_by_query(reviews: List[str], keywords: List[str]) -> List[str]:
    """
    Filter reviews containing any of the given query keywords (case-insensitive).
    """
    if not reviews or not keywords:
        return []

    nlp = _load_model()

    # Lemmatize keywords
    kw_doc = nlp(" ".join([str(k) for k in keywords if k]))
    keyword_lemmas = {t.lemma_.lower() for t in kw_doc if not t.is_stop and not t.is_punct}

    if not keyword_lemmas:
        return []

    filtered: List[str] = []
    for text in reviews:
        if text is None:
            continue
        text_str = str(text)
        doc = nlp(text_str)
        review_lemmas = {t.lemma_.lower() for t in doc if not t.is_stop and not t.is_punct}
        if keyword_lemmas & review_lemmas:
            filtered.append(text_str)

    return filtered


__all__ = [
    "detect_need",
    "filter_reviews_by_need",
    "filter_reviews_by_query",
    "extract_query_keywords",
]
