"""Topic detection in travel reviews (zero-shot, multi-label)."""
from collections import Counter

from . import config
from .models import zero_shot_pipe


def _to_topics(result: dict, threshold: float) -> list:
    return [{"topic": label, "score": round(score, 3)}
            for label, score in zip(result["labels"], result["scores"])
            if score >= threshold]


def detect_topics(text: str, threshold: float = config.TOPIC_THRESHOLD) -> list:
    """Topics whose entailment score passes the threshold, best first."""
    result = zero_shot_pipe()(text, candidate_labels=config.TOPIC_LABELS,
                              hypothesis_template=config.TOPIC_TEMPLATE,
                              multi_label=True)
    return _to_topics(result, threshold)


def detect_topics_batch(texts: list,
                        threshold: float = config.TOPIC_THRESHOLD) -> list:
    """Same as detect_topics for many reviews (one pipeline call)."""
    results = zero_shot_pipe()(list(texts), candidate_labels=config.TOPIC_LABELS,
                               hypothesis_template=config.TOPIC_TEMPLATE,
                               multi_label=True)
    if isinstance(results, dict):  # a single text returns a dict, not a list
        results = [results]
    return [_to_topics(r, threshold) for r in results]


def topic_frequency(topics_per_review: list) -> Counter:
    """How many reviews mention each topic."""
    return Counter(t["topic"] for topics in topics_per_review for t in topics)
