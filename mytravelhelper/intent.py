"""Intent classification and entity extraction for user travel requests."""
import re

from . import config
from .models import ner_pipe, zero_shot_pipe

_MONTHS = ("january|february|march|april|may|june|july|august|september|"
           "october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|"
           "oct|nov|dec")
_WEEKDAYS = "monday|tuesday|wednesday|thursday|friday|saturday|sunday"

# Travel-specific entities that a general NER model does not cover.
_REGEX_ENTITIES = {
    "DATE": re.compile(
        rf"\b(\d{{1,2}}(st|nd|rd|th)?\s+(of\s+)?({_MONTHS})|({_MONTHS})\s+\d{{1,2}}"
        rf"(st|nd|rd|th)?|\d{{1,2}}/\d{{1,2}}(/\d{{2,4}})?|(next|this)\s+"
        rf"(week|weekend|month|{_WEEKDAYS})|tomorrow|tonight|today)\b",
        re.IGNORECASE),
    "MONEY": re.compile(
        r"(\$\s?\d[\d,.]*|\b\d[\d,.]*\s?(usd|vnd|eur|dollars?|euros?|"
        r"million vnd|k)\b)", re.IGNORECASE),
    "DURATION": re.compile(r"\b\d+\s+(nights?|days?|weeks?)\b", re.IGNORECASE),
    "PEOPLE": re.compile(
        r"\b(\d+|two|three|four|five|six)\s+(people|persons|adults?|kids|"
        r"children|guests|travellers|travelers)\b", re.IGNORECASE),
}

_NER_NAMES = {"LOC": "LOCATION", "PER": "PERSON", "ORG": "ORGANIZATION",
              "MISC": "MISC"}


def classify_intent(text: str, top_k: int = 3) -> list:
    """Top-k intents with scores (zero-shot, single-label)."""
    result = zero_shot_pipe()(text, candidate_labels=config.INTENT_LABELS,
                              hypothesis_template=config.INTENT_TEMPLATE)
    pairs = zip(result["labels"][:top_k], result["scores"][:top_k])
    return [{"intent": label, "score": round(score, 3)} for label, score in pairs]


def extract_entities(text: str) -> list:
    """Named entities from the NER model plus regex-based travel entities."""
    entities = [
        {"text": e["word"], "type": _NER_NAMES.get(e["entity_group"], e["entity_group"]),
         "score": round(float(e["score"]), 3), "source": "model"}
        for e in ner_pipe()(text)
    ]
    for etype, pattern in _REGEX_ENTITIES.items():
        entities += [{"text": m.group(0), "type": etype, "score": 1.0,
                      "source": "regex"} for m in pattern.finditer(text)]
    return entities


def analyze_request(text: str) -> dict:
    intents = classify_intent(text)
    return {"intent": intents[0]["intent"], "intents": intents,
            "entities": extract_entities(text)}
