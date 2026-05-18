"""
Core package for the LCS Semantic Similarity engine.

Exposes:
    - Preprocessor: text cleaning, tokenization, stopword removal
    - LCSEngine: dynamic programming LCS with synonym-aware matching
    - Metrics: exact-match, manual TF-IDF cosine similarity, timing wrapper
"""
from .lcs_engine import LCSEngine
from .preprocessor import Preprocessor
from .metrics import (
    exact_keyword_match,
    cosine_similarity_tfidf,
    time_execution,
)

__all__ = [
    "Preprocessor",
    "LCSEngine",
    "exact_keyword_match",
    "cosine_similarity_tfidf",
    "time_execution",
]