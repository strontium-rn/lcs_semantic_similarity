"""
Benchmarking metrics.

Three classical similarity measurements plus a timing wrapper:

    1. exact_keyword_match  - Jaccard-style intersection/length
    2. cosine_similarity_tfidf - manual TF-IDF then cosine similarity
    3. time_execution       - decorator/wrapper returning (result, ms)
"""

import math
import time
from collections import Counter


# ----------------------------------------------------------------------
# 1. Exact keyword match
# ----------------------------------------------------------------------
def exact_keyword_match(tokens_a: list, tokens_b: list) -> float:
    """
    Return |A ∩ B| / max(|A|, |B|).

    This is a strict bag-of-words overlap ratio (no synonyms, no order).
    """
    if not tokens_a or not tokens_b:
        return 0.0
    set_a = set(tokens_a)
    set_b = set(tokens_b)
    intersection = set_a & set_b
    denom = max(len(set_a), len(set_b))
    if denom == 0:
        return 0.0
    return round(len(intersection) / denom, 4)


# ----------------------------------------------------------------------
# 2. TF-IDF cosine similarity (computed by hand, no sklearn)
# ----------------------------------------------------------------------
def _term_frequency(tokens: list) -> dict:
    """Raw term-frequency dict for a single document."""
    if not tokens:
        return {}
    counts = Counter(tokens)
    total = float(len(tokens))
    return {term: cnt / total for term, cnt in counts.items()}


def _inverse_document_frequency(docs: list) -> dict:
    """
    IDF computed over the supplied corpus of documents.

    Uses the smoothed formula:
        idf(t) = ln( (1 + N) / (1 + df(t)) ) + 1
    which prevents division-by-zero and zero-weights and behaves like
    sklearn's default smoothing.
    """
    n = len(docs)
    df = {}
    for doc in docs:
        for term in set(doc):
            df[term] = df.get(term, 0) + 1
    idf = {}
    for term, freq in df.items():
        idf[term] = math.log((1 + n) / (1 + freq)) + 1
    return idf


def _tfidf_vector(tokens: list, idf: dict) -> dict:
    """Sparse TF-IDF vector represented as a {term: weight} dict."""
    tf = _term_frequency(tokens)
    return {term: tf_val * idf.get(term, 0.0) for term, tf_val in tf.items()}


def _dot(v1: dict, v2: dict) -> float:
    """Dot product of two sparse vectors."""
    # Iterate over the smaller dict for efficiency.
    if len(v1) > len(v2):
        v1, v2 = v2, v1
    return sum(weight * v2.get(term, 0.0) for term, weight in v1.items())


def _magnitude(v: dict) -> float:
    """Euclidean norm of a sparse vector."""
    return math.sqrt(sum(w * w for w in v.values()))


def cosine_similarity_tfidf(tokens_a: list, tokens_b: list) -> float:
    """
    Manual TF-IDF cosine similarity between two token lists.

    Each token list is treated as one document; the IDF is computed
    over this 2-document mini-corpus. Returns a value in [0, 1].
    """
    if not tokens_a or not tokens_b:
        return 0.0

    idf = _inverse_document_frequency([tokens_a, tokens_b])
    vec_a = _tfidf_vector(tokens_a, idf)
    vec_b = _tfidf_vector(tokens_b, idf)

    mag_a = _magnitude(vec_a)
    mag_b = _magnitude(vec_b)
    if mag_a == 0.0 or mag_b == 0.0:
        return 0.0

    return round(_dot(vec_a, vec_b) / (mag_a * mag_b), 4)


# ----------------------------------------------------------------------
# 3. Execution-time wrapper
# ----------------------------------------------------------------------
def time_execution(func, *args, **kwargs):
    """
    Run `func(*args, **kwargs)` and return (result, elapsed_ms).

    Uses time.perf_counter for monotonic high-resolution timing, then
    rounds milliseconds to 4 decimals so even sub-millisecond calls are
    reported with useful precision.
    """
    start = time.perf_counter()
    result = func(*args, **kwargs)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return result, round(elapsed_ms, 4)