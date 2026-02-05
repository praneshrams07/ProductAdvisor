from __future__ import annotations

from typing import Dict, Iterable, List, Tuple


def _extract_phrases(phrases: Iterable) -> List[str]:
    """Normalize phrases list to a list of strings."""
    out: List[str] = []
    for item in phrases or []:
        if isinstance(item, (list, tuple)) and item:
            out.append(str(item[0]))
        else:
            out.append(str(item))
    return out


def generate_insights(sentiment_summary: Dict, keywords: Dict) -> Dict[str, str]:
    """
    Generate rule-based buying insights from sentiment summary and keywords.
    """
    percentages = sentiment_summary.get("percentages", {}) if sentiment_summary else {}
    pos_pct = float(percentages.get("pos", 0.0)) * 100
    neg_pct = float(percentages.get("neg", 0.0)) * 100

    top_complaints = keywords.get("top_complaints", []) if keywords else []
    complaint_phrases = _extract_phrases(top_complaints)

    red_flags = {"battery", "durability", "quality"}
    flagged = [p for p in complaint_phrases if any(w in p.lower() for w in red_flags)]

    verdict = get_overall_verdict({"pos": pos_pct / 100, "neg": neg_pct / 100})
    if verdict == "positive":
        recommendation = "recommended"
    elif verdict == "risky":
        recommendation = "not recommended"
    else:
        recommendation = "mixed"

    if recommendation == "recommended":
        who_should_buy = "Buyers seeking generally positive feedback and reliable performance."
        who_should_avoid = "Those with very specific niche needs may want to double-check specs."
    elif recommendation == "not recommended":
        who_should_buy = "Buyers who are price-sensitive and willing to accept tradeoffs."
        who_should_avoid = "Anyone expecting consistent quality or long-term reliability."
    else:
        who_should_buy = "Buyers with moderate expectations who value the main strengths mentioned in reviews."
        who_should_avoid = "Risk-averse buyers who want consistently high ratings."

    warning = ""
    if flagged:
        warning = (
            "Key complaint themes include "
            + ", ".join(sorted({p for p in flagged}))
            + ", so consider these before purchasing."
        )

    summary_paragraph = (
        f"Overall sentiment is {recommendation}. "
        f"Positive reviews account for {pos_pct:.1f}% and negative reviews account for {neg_pct:.1f}%. "
        + warning
    ).strip()

    return {
        "who_should_buy": who_should_buy,
        "who_should_avoid": who_should_avoid,
        "summary_paragraph": summary_paragraph,
    }


def get_overall_verdict(sentiment_percentages: Dict[str, float]) -> str:
    """
    Return overall verdict based on sentiment percentages.

    Rules:
    - positive >= 65% -> "positive"
    - negative >= 40% -> "risky"
    - otherwise -> "mixed"
    """
    pos = float(sentiment_percentages.get("pos", 0.0)) * 100
    neg = float(sentiment_percentages.get("neg", 0.0)) * 100

    if pos >= 65:
        return "positive"
    if neg >= 40:
        return "risky"
    return "mixed"


def generate_need_insight(need: str, sentiment_pct: Dict[str, float], key_phrases: List[str]) -> str:
    """
    Generate a buyer-friendly recommendation for a specific need.

    sentiment_pct should contain: {"pos": float, "neu": float, "neg": float}
    key_phrases is a list of notable phrases to mention.
    """
    need_label = (need or "general use").strip().lower()
    pos = float(sentiment_pct.get("pos", 0.0)) * 100
    neg = float(sentiment_pct.get("neg", 0.0)) * 100

    verdict = get_overall_verdict(sentiment_pct)
    if verdict == "positive":
        tone = "strong fit"
        guidance = "This looks like a solid choice"
    elif verdict == "risky":
        tone = "risky"
        guidance = "This may not be the best pick"
    else:
        tone = "mixed"
        guidance = "This could work depending on your priorities"

    phrases = [p for p in key_phrases if p][:5]
    phrase_text = ""
    if phrases:
        phrase_text = " Key themes mentioned include: " + ", ".join(phrases) + "."

    return (
        f"For {need_label}, this is a {tone} option. {guidance} "
        f"based on sentiment (positive {pos:.1f}%, negative {neg:.1f}%)."
        f"{phrase_text}"
    )


def generate_query_insight(filtered_reviews: List[str], min_reviews: int = 5) -> str:
    """
    Generate a natural-language insight from a filtered review set.
    """
    if not filtered_reviews or len(filtered_reviews) < min_reviews:
        return (
            "There are only a few matching reviews, so the data is limited. "
            "Consider broadening the query or using a related keyword for a fuller view."
        )

    # Local import to avoid hard dependency at module import time.
    from sentiment import analyze_need_sentiment

    sentiment_pct = analyze_need_sentiment(filtered_reviews)
    pos = sentiment_pct.get("pos", 0.0) * 100
    neu = sentiment_pct.get("neu", 0.0) * 100
    neg = sentiment_pct.get("neg", 0.0) * 100

    verdict_label = get_overall_verdict(sentiment_pct)
    if verdict_label == "positive":
        verdict = "Overall feedback is largely positive"
    elif verdict_label == "risky":
        verdict = "Overall feedback is mostly negative"
    else:
        verdict = "Feedback is mixed"

    return (
        f"{verdict} for the filtered reviews. "
        f"Positive {pos:.1f}%, neutral {neu:.1f}%, negative {neg:.1f}%. "
        "Use this as a directional signal alongside specific needs."
    )

def generate_need_based_insight(
    user_query: str, sentiment_summary: Dict, key_phrases: List[str]
) -> str:
    """
    Generate a buyer-friendly recommendation based on a user query.
    """
    need_label = user_query or "your needs"
    sentiment_pct = sentiment_summary.get("percentages", {}) if sentiment_summary else {}
    return generate_need_insight(need_label, sentiment_pct, key_phrases)


__all__ = [
    "get_overall_verdict",
    "generate_insights",
    "generate_need_insight",
    "generate_query_insight",
    "generate_need_based_insight",
]
