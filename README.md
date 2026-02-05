# AI Product Review Advisor

Get buyer-focused insights from real customer reviews. This project loads reviews from multiple datasets of amazon and flipkart from kaggle, analyzes sentiment, extracts need-aware signals, and presents a simple Streamlit app for quick decisions.

## Features

- Flexible product matching (handles hyphens, underscores, and partial matches)
- Need-aware review filtering using spaCy lemmatization
- Sentiment analysis with NLTK VADER
- Rule-based recommendation verdicts
- Streamlit UI for fast exploration

## Project Structure

- `app.py` — Streamlit app
- `run_pipeline.py` — End-to-end pipeline runner
- `test_query_pipeline.py` — Need-aware pipeline test script
- `Data/` — CSV sources (`Amazon.csv`, `Flipkart.csv`)
- `src/`
  - `reviews.py` — data loading + product matching
  - `sentiment.py` — VADER sentiment helpers
  - `keywords.py` — phrase extraction + polarization detection
  - `insights.py` — verdict + insight generation
  - `need_analyzer.py` — query keyword extraction + filtering

## Requirements

- Python 3.9+
- `pandas`
- `nltk`
- `spacy`
- `streamlit`

The app automatically downloads the NLTK VADER lexicon and the spaCy `en_core_web_sm` model if they are not installed.

## Setup

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv venv
source venv/bin/activate
pip install pandas nltk spacy streamlit
```

Optional: pre-download models (the code will also auto-download on first run):

```bash
python -m nltk.downloader vader_lexicon
python -m spacy download en_core_web_sm
```

## Run the Streamlit App

```bash
streamlit run app.py
```

## Run the Pipeline (CLI)

```bash
python run_pipeline.py "iphone"
```

## Run the Need-Aware Test Script

```bash
python test_query_pipeline.py
```

## How It Works (High Level)

1. Load and merge review datasets
2. Normalize product names and match flexibly (with fuzzy fallback)
3. Extract query keywords (nouns/adjectives)
4. Filter reviews using lemma-based matching
5. Run VADER sentiment analysis
6. Generate rule-based recommendations and insights

## Recommendation Rules

- Positive >= 65% → **Positive**
- Negative >= 40% → **Risky**
- Otherwise → **Mixed**

## Notes

- If no relevant reviews are found, the app will suggest broadening the query.
- For best results, use specific product names and questions.

