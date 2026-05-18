"""
Preprocessor module.

Provides a Preprocessor class that performs:
    1. Lowercasing
    2. Punctuation stripping
    3. Whitespace tokenization
    4. Stopword removal (with a hardcoded fallback list so the system
       runs out-of-the-box, optionally augmented by nltk if present).
"""

import re
import string


class Preprocessor:
    """Lightweight, dependency-tolerant text preprocessor."""

    # A hardcoded fallback list of common English stopwords (40+ entries).
    # This guarantees the system runs even if the user never downloads
    # nltk corpora.
    DEFAULT_STOPWORDS = {
        "a", "an", "the", "and", "or", "but", "if", "while", "is", "am",
        "are", "was", "were", "be", "been", "being", "have", "has", "had",
        "do", "does", "did", "of", "at", "by", "for", "with", "about",
        "against", "between", "into", "through", "during", "before",
        "after", "above", "below", "to", "from", "up", "down", "in",
        "out", "on", "off", "over", "under", "again", "further", "then",
        "once", "here", "there", "when", "where", "why", "how", "all",
        "any", "both", "each", "few", "more", "most", "other", "some",
        "such", "no", "nor", "not", "only", "own", "same", "so", "than",
        "too", "very", "s", "t", "can", "will", "just", "don", "should",
        "now", "i", "me", "my", "we", "our", "you", "your", "he", "him",
        "his", "she", "her", "it", "its", "they", "them", "their", "this",
        "that", "these", "those",
    }

    def __init__(self, use_nltk_stopwords: bool = False, extra_stopwords=None):
        """
        Args:
            use_nltk_stopwords: If True, try to augment the stopword set
                with nltk's English stopwords corpus. Falls back silently
                if nltk data is unavailable.
            extra_stopwords: Optional iterable of additional stopwords.
        """
        self.stopwords = set(self.DEFAULT_STOPWORDS)

        if use_nltk_stopwords:
            try:
                from nltk.corpus import stopwords as nltk_stopwords  # type: ignore
                self.stopwords |= set(nltk_stopwords.words("english"))
            except Exception:
                # Silent fallback - the default set is sufficient.
                pass

        if extra_stopwords:
            self.stopwords |= set(w.lower() for w in extra_stopwords)

        # Pre-compile the punctuation translation table once for speed.
        self._punct_table = str.maketrans("", "", string.punctuation)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def clean(self, text: str) -> str:
        """Lowercase, strip punctuation, collapse whitespace."""
        if text is None:
            return ""
        text = text.lower()
        text = text.translate(self._punct_table)
        # Collapse any run of whitespace into a single space.
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def tokenize(self, text: str) -> list:
        """Cleans then splits on whitespace into a list of tokens."""
        cleaned = self.clean(text)
        if not cleaned:
            return []
        return cleaned.split(" ")

    def remove_stopwords(self, tokens: list) -> list:
        """Filter out stopwords from a token list."""
        return [t for t in tokens if t and t not in self.stopwords]

    def process(self, text: str, drop_stopwords: bool = True) -> list:
        """End-to-end pipeline: clean → tokenize → (optionally) drop stopwords."""
        tokens = self.tokenize(text)
        if drop_stopwords:
            tokens = self.remove_stopwords(tokens)
        return tokens