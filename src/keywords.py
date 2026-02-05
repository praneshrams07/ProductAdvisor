from __future__ import annotations

from collections import Counter
from typing import Dict, List, Tuple

import spacy


def _load_model():
    """Load the spaCy English model, downloading if missing."""
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        # Attempt a one-time download if the model isn't installed.
        from spacy.cli import download

        download("en_core_web_sm")
        return spacy.load("en_core_web_sm")


def _clean_phrase(span) -> str:
    """Remove stopwords and lowercase the remaining tokens in a noun phrase."""
    tokens = [t.text.lower() for t in span if not t.is_stop and not t.is_punct]
    return " ".join(tokens).strip()


def extract_top_phrases(reviews: List[str], top_n: int = 5) -> List[Tuple[str, int]]:
    """
    Extract the top N most common noun phrases from a list of review strings.

    Returns a list of (phrase, count) tuples.
    """
    if not reviews or top_n <= 0:
        return []

    nlp = _load_model()
    counts: Counter[str] = Counter()

    for text in reviews:
        if text is None:
            continue
        doc = nlp(str(text))
        for chunk in doc.noun_chunks:
            phrase = _clean_phrase(chunk)
            if phrase:
                counts[phrase] += 1

    return counts.most_common(top_n)


def detect_polarization(labelled_reviews: List[Dict[str, str]]) -> List[str]:
    """
    Find phrases that appear in both positive and negative reviews.

    labelled_reviews items should contain: {"text": str, "sentiment": "pos/neu/neg"}.
    Returns a list of polarizing phrases sorted by combined frequency.
    """
    positives: List[str] = []
    negatives: List[str] = []

    for item in labelled_reviews or []:
        sentiment = (item.get("sentiment") or "").lower()
        text = item.get("text")
        if not text:
            continue
        if sentiment == "pos":
            positives.append(text)
        elif sentiment == "neg":
            negatives.append(text)

    if not positives or not negatives:
        return []

    nlp = _load_model()
    pos_counts: Counter[str] = Counter()
    neg_counts: Counter[str] = Counter()

    for text in positives:
        doc = nlp(str(text))
        for chunk in doc.noun_chunks:
            phrase = _clean_phrase(chunk)
            if phrase:
                pos_counts[phrase] += 1

    for text in negatives:
        doc = nlp(str(text))
        for chunk in doc.noun_chunks:
            phrase = _clean_phrase(chunk)
            if phrase:
                neg_counts[phrase] += 1

    polarizing = []
    for phrase in pos_counts.keys() & neg_counts.keys():
        polarizing.append((phrase, pos_counts[phrase] + neg_counts[phrase]))

    polarizing.sort(key=lambda x: x[1], reverse=True)
    return [p for p, _ in polarizing]

def get_sentiment_keywords(labelled_reviews: List[Dict[str, str]], top_n: int = 5) -> Dict[str, List[Tuple[str, int]]]:
    """
    Extract top phrases from positive and negative reviews.

    labelled_reviews items should contain: {"text": str, "sentiment": "pos/neu/neg"}.
    Returns dict with top positives and top complaints (negatives).
    """
    positives: List[str] = []
    negatives: List[str] = []

    for item in labelled_reviews or []:
        sentiment = (item.get("sentiment") or "").lower()
        text = item.get("text")
        if not text:
            continue
        if sentiment == "pos":
            positives.append(text)
        elif sentiment == "neg":
            negatives.append(text)

    return {
        "top_positives": extract_top_phrases(positives, top_n=top_n),
        "top_complaints": extract_top_phrases(negatives, top_n=top_n),
    }


__all__ = ["extract_top_phrases", "get_sentiment_keywords", "detect_polarization"]
