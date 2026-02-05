from __future__ import annotations

from typing import Dict, List

import nltk
from nltk.sentiment import SentimentIntensityAnalyzer


def _ensure_vader() -> None:
    """Download the VADER lexicon if it's not already present."""
    try:
        nltk.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)


def analyze_sentiment(reviews: List[str]) -> Dict:
    """
    Analyze sentiment for a list of review strings using NLTK VADER.

    Returns a dict with counts, percentages, and labelled reviews.
    """
    _ensure_vader()
    analyzer = SentimentIntensityAnalyzer()

    counts = {"pos": 0, "neu": 0, "neg": 0}
    labelled_reviews: List[Dict[str, str]] = []

    for text in reviews:
        if text is None:
            continue
        text_str = str(text)
        score = analyzer.polarity_scores(text_str)["compound"]

        if score >= 0.05:
            label = "pos"
        elif score <= -0.05:
            label = "neg"
        else:
            label = "neu"

        counts[label] += 1
        labelled_reviews.append({"text": text_str, "sentiment": label})

    total = sum(counts.values())
    if total == 0:
        percentages = {"pos": 0.0, "neu": 0.0, "neg": 0.0}
    else:
        percentages = {
            "pos": counts["pos"] / total,
            "neu": counts["neu"] / total,
            "neg": counts["neg"] / total,
        }

    return {
        "counts": counts,
        "percentages": percentages,
        "labelled_reviews": labelled_reviews,
    }


def analyze_need_sentiment(filtered_reviews: List[str]) -> Dict[str, float]:
    """
    Analyze sentiment for filtered reviews and return percentage distribution.
    """
    summary = analyze_sentiment(filtered_reviews)
    percentages = summary.get("percentages", {})
    return {
        "pos": float(percentages.get("pos", 0.0)),
        "neu": float(percentages.get("neu", 0.0)),
        "neg": float(percentages.get("neg", 0.0)),
    }


__all__ = ["analyze_sentiment"]
