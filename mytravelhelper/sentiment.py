"""Overall and aspect-based sentiment analysis of travel reviews."""
import re
from collections import Counter

from . import config
from .models import absa_pipe, sentiment_pipe

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?;])\s+|\s+but\s+", flags=re.IGNORECASE)
_ASPECT_PATTERNS = {
    aspect: re.compile(r"\b(" + "|".join(map(re.escape, words)) + r")\b",
                       flags=re.IGNORECASE)
    for aspect, words in config.ASPECT_KEYWORDS.items()
}


def split_sentences(text: str) -> list:
    """Split a review into clauses so each aspect is judged in its own context."""
    return [s.strip() for s in _SENTENCE_SPLIT.split(text) if s and s.strip()]


def detect_aspects(sentence: str) -> list:
    """Return (aspect, matched_term) for every aspect mentioned in the sentence.

    The matched term (e.g. "breakfast") is what the ABSA model receives,
    because it actually occurs in the sentence; the aspect name ("food")
    is only used to group results.
    """
    found = []
    for aspect, pattern in _ASPECT_PATTERNS.items():
        match = pattern.search(sentence)
        if match:
            found.append((aspect, match.group(0).lower()))
    return found


def overall_sentiment(text: str) -> dict:
    """POSITIVE / NEGATIVE label for the whole review."""
    result = sentiment_pipe()(text, truncation=True)[0]
    return {"label": result["label"], "score": round(result["score"], 3)}


def aspect_sentiment(text: str) -> list:
    """One row per (sentence, aspect) pair found in the review."""
    triples = [(s, aspect, term) for s in split_sentences(text)
               for aspect, term in detect_aspects(s)]
    if not triples:
        return []
    inputs = [{"text": s, "text_pair": term} for s, _, term in triples]
    outputs = absa_pipe()(inputs)  # one pipeline call for all pairs
    return [
        {"aspect": aspect, "term": term, "sentence": s,
         "sentiment": o["label"], "score": round(o["score"], 3)}
        for (s, aspect, term), o in zip(triples, outputs)
    ]


def summarize_aspects(rows: list) -> dict:
    """Aspect -> dominant sentiment across all sentences that mention it."""
    votes = {}
    for row in rows:
        votes.setdefault(row["aspect"], Counter())[row["sentiment"]] += row["score"]
    return {aspect: c.most_common(1)[0][0] for aspect, c in votes.items()}


def analyze_review(text: str) -> dict:
    rows = aspect_sentiment(text)
    return {
        "overall": overall_sentiment(text),
        "aspects": rows,
        "aspect_summary": summarize_aspects(rows),
    }
