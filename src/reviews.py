from __future__ import annotations

from pathlib import Path
from difflib import get_close_matches
from typing import List

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "Data"


def _load_dataset(csv_path: Path, source: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(csv_path)
    except UnicodeDecodeError:
        df = pd.read_csv(csv_path, encoding="latin1")

    # Clean up headers (strip whitespace, drop empty/unnamed columns)
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, [c for c in df.columns if c and not c.lower().startswith("unnamed")]]

    # Normalize column mapping
    lower_cols = {c.lower(): c for c in df.columns}
    product_col = (
        lower_cols.get("productname")
        or lower_cols.get("product_name")
        or lower_cols.get("product name")
    )
    review_col = lower_cols.get("review") or lower_cols.get("review_text")

    if not product_col or not review_col:
        raise KeyError(
            f"Missing required columns in {csv_path.name}. "
            f"Found: {list(df.columns)}"
        )

    df = df.rename(columns={product_col: "product_name", review_col: "review_text"})
    df["source"] = source
    return df


def load_all_reviews() -> pd.DataFrame:
    amazon = _load_dataset(DATA_DIR / "Amazon.csv", "amazon")
    flipkart = _load_dataset(DATA_DIR / "Flipkart.csv", "flipkart")

    merged = pd.concat([amazon, flipkart], ignore_index=True)
    merged = merged.dropna(subset=["product_name", "review_text"]).drop_duplicates()
    return merged


_REVIEWS_DF: pd.DataFrame | None = None


def _normalize_text(text: str) -> str:
    """
    Normalize text for flexible matching.

    - lowercase
    - replace hyphens/underscores with spaces
    - collapse extra whitespace
    """
    normalized = str(text).lower().replace("-", " ").replace("_", " ")
    return " ".join(normalized.split())


def _find_matches(product_keyword: str) -> pd.Series:
    """
    Return a boolean mask for matched product rows.
    """
    if not product_keyword:
        return pd.Series([False] * len(_REVIEWS_DF))  # type: ignore[arg-type]

    query = _normalize_text(product_keyword)
    if not query:
        return pd.Series([False] * len(_REVIEWS_DF))  # type: ignore[arg-type]

    product_norm = _REVIEWS_DF["product_name"].astype(str).map(_normalize_text)
    query_tokens = query.split()

    def _matches(name: str) -> bool:
        return all(token in name for token in query_tokens)

    mask = product_norm.map(_matches)
    if mask.any():
        return mask

    # Fallback: fuzzy match against normalized product names
    unique_norm = product_norm.dropna().unique().tolist()
    close = get_close_matches(query, unique_norm, n=5, cutoff=0.6)
    if not close:
        return pd.Series([False] * len(_REVIEWS_DF))  # type: ignore[arg-type]

    return product_norm.isin(close)


def get_reviews(product_keyword: str) -> List[str]:
    """
    Filter reviews where product_name contains the keyword (case-insensitive).
    Returns a list of review_text strings.
    """
    global _REVIEWS_DF
    if _REVIEWS_DF is None:
        _REVIEWS_DF = load_all_reviews()

    mask = _find_matches(product_keyword)
    return _REVIEWS_DF.loc[mask, "review_text"].tolist()


def get_matched_products(product_keyword: str) -> List[str]:
    """
    Return a list of matched product names for a given keyword.
    """
    global _REVIEWS_DF
    if _REVIEWS_DF is None:
        _REVIEWS_DF = load_all_reviews()

    mask = _find_matches(product_keyword)
    return _REVIEWS_DF.loc[mask, "product_name"].dropna().unique().tolist()


__all__ = ["load_all_reviews", "get_reviews", "get_matched_products"]
