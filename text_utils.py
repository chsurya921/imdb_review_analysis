"""Shared text-cleaning and preprocessing utilities for the IMDb sentiment project.

Both project.ipynb and app.py import from this module so training and
dashboard inference apply the exact same normalization, stop-word filtering,
and lemmatization steps.
"""

import os
import re
from functools import lru_cache

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

_LOCAL_NLTK_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nltk_data")
if os.path.isdir(_LOCAL_NLTK_DIR) and _LOCAL_NLTK_DIR not in nltk.data.path:
    nltk.data.path.insert(0, _LOCAL_NLTK_DIR)

RANDOM_STATE = 42
MAX_SEQUENCE_LEN = 250

# Keep negation words so phrases like "not good" or "never boring" do not flip polarity.
NEGATION_WORDS = {
    "no",
    "not",
    "nor",
    "never",
    "neither",
    "none",
    "nothing",
    "nowhere",
    "hardly",
    "barely",
    "scarcely",
}

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_HTML_ENTITY_RE = re.compile(r"&(?:#\d+|#x[\da-fA-F]+|[a-zA-Z]+);")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_NEG_CONTRACTION_RE = re.compile(r"\b([a-z]+)n['’]t\b")
_DIGIT_RE = re.compile(r"\d+")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_MULTI_SPACE_RE = re.compile(r"\s+")


@lru_cache(maxsize=1)
def get_stop_words() -> set[str]:
    """Return English NLTK stop words with negation words preserved."""
    sw = set(stopwords.words("english"))
    return sw - NEGATION_WORDS


@lru_cache(maxsize=1)
def get_lemmatizer() -> WordNetLemmatizer:
    """Return a cached WordNetLemmatizer instance."""
    return WordNetLemmatizer()


def clean_text_regex(text: str) -> str:
    """Apply string operations and RegEx cleaning to raw review text.

    Steps:
    1. Strip outer whitespace, normalize non-breaking spaces, and lowercase.
    2. Remove HTML tags, HTML entities, and URLs.
    3. Expand negative contractions (e.g., "wasn't" -> "was not").
    4. Remove digits and remaining punctuation/symbols.
    5. Collapse extra whitespace with split/join.
    """
    if text is None or not isinstance(text, str):
        return ""
    cleaned = text.strip().replace("\xa0", " ").lower()
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _HTML_ENTITY_RE.sub(" ", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    # Handle irregular n't contractions before the generic rule.
    cleaned = re.sub(r"\bwon['’]t\b", "will not", cleaned)
    cleaned = re.sub(r"\bcan['’]t\b", "can not", cleaned)
    cleaned = re.sub(r"\bshan['’]t\b", "shall not", cleaned)
    cleaned = _NEG_CONTRACTION_RE.sub(r"\1 not", cleaned)
    cleaned = _DIGIT_RE.sub(" ", cleaned)
    cleaned = _NON_ALPHA_RE.sub(" ", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    return " ".join(cleaned.split())


def preprocess_tokens(
    text: str,
    stop_words: set[str] | None = None,
    lemmatizer: WordNetLemmatizer | None = None,
    use_lemmatizer: bool = True,
) -> list[str]:
    """Clean text, tokenize with NLTK, drop non-negation stop words, and lemmatize."""
    cleaned = clean_text_regex(text)
    if not cleaned:
        return []
    sw = stop_words if stop_words is not None else get_stop_words()
    lem = lemmatizer if lemmatizer is not None else get_lemmatizer()

    tokens = word_tokenize(cleaned)
    processed = []
    for tok in tokens:
        if len(tok) <= 1 or tok in sw:
            continue
        if use_lemmatizer:
            tok = lem.lemmatize(tok)
        if len(tok) > 1 and tok not in sw:
            processed.append(tok)
    return processed


def preprocess_text(
    text: str,
    stop_words: set[str] | None = None,
    lemmatizer: WordNetLemmatizer | None = None,
    use_lemmatizer: bool = True,
) -> str:
    """Return space-joined preprocessed tokens for vectorizers and tokenizers."""
    return " ".join(
        preprocess_tokens(
            text,
            stop_words=stop_words,
            lemmatizer=lemmatizer,
            use_lemmatizer=use_lemmatizer,
        )
    )


def overall_score_band(score: float) -> str:
    """Map an overall corpus score (0-1) to its descriptive band."""
    if score < 0.4:
        return "mostly negative"
    if score <= 0.6:
        return "mixed"
    return "mostly positive"


def review_sentiment_description(prob: float) -> str:
    """Map a single review's P(positive) to a plain-language description."""
    if prob >= 0.80:
        return "strongly positive"
    if prob >= 0.60:
        return "moderately positive"
    if prob >= 0.40:
        return "mixed / uncertain"
    if prob >= 0.20:
        return "moderately negative"
    return "strongly negative"
