from __future__ import annotations

from pathlib import Path
import sys
from typing import List

import streamlit as st
import spacy


def _ensure_src_on_path() -> None:
    root = Path(__file__).resolve().parent
    src = root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))


_ensure_src_on_path()

from reviews import get_reviews, get_matched_products  # noqa: E402
from need_analyzer import extract_query_keywords, filter_reviews_by_query  # noqa: E402
from sentiment import analyze_sentiment  # noqa: E402
from insights import generate_need_based_insight, get_overall_verdict  # noqa: E402


def _render_recommendation(percentages: dict) -> None:
    verdict = get_overall_verdict(percentages)
    if verdict == "positive":
        st.success("Overall feedback leans positive. This looks like a solid option for most buyers.")
    elif verdict == "risky":
        st.error("Overall feedback leans negative. You may want to consider alternatives.")
    else:
        st.warning("Feedback looks mixed. The best choice depends on your priorities.")


def _safe_sample(reviews: List[str], count: int = 5) -> List[str]:
    return [r for r in reviews if r][:count]


def _load_spacy_model():
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        from spacy.cli import download

        download("en_core_web_sm")
        return spacy.load("en_core_web_sm")


def _extract_query_nouns(query: str) -> List[str]:
    if not query:
        return []
    nlp = _load_spacy_model()
    doc = nlp(query)
    nouns = [
        t.lemma_.lower()
        for t in doc
        if t.pos_ in {"NOUN", "PROPN"} and not t.is_stop and not t.is_punct
    ]
    seen = set()
    ordered = []
    for n in nouns:
        if n not in seen:
            seen.add(n)
            ordered.append(n)
    return ordered


def main() -> None:
    st.set_page_config(page_title="Product Advisor", layout="wide")

    st.title("AI Product Advisor")
    st.caption("Get buyer-focused insights from real customer reviews")

    st.markdown("---")

    st.subheader("Ask a question about the product")
    product_name = st.text_input(
        "Product name",
        placeholder="e.g., Mamaearth Face Wash 100 ml",
    )
    user_query = st.text_input(
        "Your question",
        placeholder="Is this good for oily skin?",
    )

    if st.button("Analyze Reviews"):
        if not product_name.strip():
            st.warning("Please enter a product name to continue.")
            return
        if not user_query.strip():
            st.warning("Please enter a question or need to continue.")
            return

        with st.spinner("Analyzing customer feedback..."):
            reviews = get_reviews(product_name)
            matched_products = get_matched_products(product_name)

            if not reviews:
                st.error("No reviews found for that product. Try a different product name.")
                return

            keywords = extract_query_keywords(user_query)
            filtered = filter_reviews_by_query(reviews, keywords)

            if not filtered:
                st.warning(
                    "We found reviews for the product, but none closely matched your question. "
                    "Try a broader query or related keywords."
                )
                return

            sentiment_summary = analyze_sentiment(filtered)
            counts = sentiment_summary.get("counts", {"pos": 0, "neu": 0, "neg": 0})
            percentages = sentiment_summary.get("percentages", {"pos": 0.0, "neu": 0.0, "neg": 0.0})

            insight = generate_need_based_insight(user_query, sentiment_summary, keywords)

        st.markdown("---")

        st.subheader("Recommendation")
        if matched_products:
            if len(matched_products) == 1:
                st.caption(f"Matched product: {matched_products[0]}")
            else:
                st.caption("Matched products: " + ", ".join(matched_products[:3]))
        _render_recommendation(percentages)

        st.subheader("Sentiment Snapshot")
        st.bar_chart(
            {
                "Positive": counts.get("pos", 0),
                "Neutral": counts.get("neu", 0),
                "Negative": counts.get("neg", 0),
            }
        )

        st.subheader("AI Insight")
        st.info(insight)

        st.caption(f"Based on {len(filtered)} relevant reviews")

        with st.expander("See sample reviews"):
            noun_keywords = _extract_query_nouns(user_query)
            if noun_keywords:
                focused = [
                    r
                    for r in filtered
                    if any(k in str(r).lower() for k in noun_keywords)
                ]
            else:
                focused = filtered
            for review in _safe_sample(focused, 5):
                st.write(f"- {review}")


if __name__ == "__main__":
    main()
