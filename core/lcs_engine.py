"""
LCS Engine with Synonym-Aware Matching.

Implements a dynamic-programming Longest Common Subsequence (LCS)
algorithm extended to recognise lexical synonyms. The traditional
equality test (a == b) is replaced by:

    match(a, b) := (a == b) OR (b in synonyms[a]) OR (a in synonyms[b])

The engine returns:
    - similarity score (normalized LCS length)
    - LCS length
    - aligned LCS tokens
    - the full 2D DP matrix (list of lists)
    - the backpointer matrix (each cell: "diag" | "up" | "left" | None)
    - the traced-back alignment path as (i, j) coordinates
"""

try:
    from nltk.corpus import wordnet
    HAS_WORDNET = True
except ImportError:
    HAS_WORDNET = False


class LCSEngine:
    """Dynamic-programming LCS with a built-in synonym dictionary."""

    # ------------------------------------------------------------------
    # Built-in synonym dictionary.
    # Each entry maps a canonical token -> set of equivalent tokens.
    # The match check is performed bidirectionally so reciprocal
    # entries are not strictly required, but listed for clarity.
    # ------------------------------------------------------------------
    DEFAULT_SYNONYMS = {
        # People
        "boy":      {"child", "kid", "lad", "youth"},
        "girl":     {"child", "kid", "lass"},
        "child":    {"boy", "girl", "kid", "youth"},
        "kid":      {"boy", "girl", "child"},
        "man":      {"guy", "gentleman", "male"},
        "woman":    {"lady", "female"},
        "person":   {"individual", "human"},
        "individual": {"person", "human"},

        # Motion / Speed
        "run":      {"sprint", "jog", "dash", "race"},
        "sprint":   {"run", "dash", "race"},
        "walk":     {"stroll", "stride", "amble"},
        "fast":     {"quick", "quickly", "rapid", "swift", "speedy"},
        "quick":    {"fast", "rapid", "swift", "speedy"},
        "quickly":  {"fast", "rapidly", "swiftly"},
        "slow":     {"sluggish", "leisurely"},

        # Size
        "big":      {"large", "huge", "enormous", "massive", "great"},
        "large":    {"big", "huge", "enormous", "massive"},
        "huge":     {"big", "large", "enormous", "massive", "gigantic"},
        "small":    {"tiny", "little", "petite", "miniature"},
        "tiny":     {"small", "little", "miniature"},
        "little":   {"small", "tiny"},

        # Emotion / State
        "happy":    {"glad", "joyful", "cheerful", "delighted", "pleased"},
        "glad":     {"happy", "joyful", "pleased"},
        "sad":      {"unhappy", "sorrowful", "gloomy", "depressed"},
        "angry":    {"mad", "furious", "irate", "annoyed"},
        "mad":      {"angry", "furious", "irate"},
        "scared":   {"afraid", "frightened", "terrified"},
        "afraid":   {"scared", "frightened", "terrified"},

        # Cognition / Speech
        "smart":    {"intelligent", "clever", "bright", "wise"},
        "clever":   {"smart", "intelligent", "bright"},
        "said":     {"stated", "uttered", "remarked", "told"},
        "told":     {"said", "informed", "stated"},
        "think":    {"believe", "consider", "reckon"},
        "believe":  {"think", "consider"},
        "know":     {"understand", "realize"},

        # Common verbs
        "begin":    {"start", "commence", "initiate"},
        "start":    {"begin", "commence", "initiate"},
        "end":      {"finish", "conclude", "terminate"},
        "finish":   {"end", "conclude", "complete"},
        "buy":      {"purchase", "acquire"},
        "purchase": {"buy", "acquire"},
        "make":     {"create", "build", "produce", "construct"},
        "create":   {"make", "build", "produce", "construct"},
        "see":      {"view", "observe", "watch", "spot"},
        "watch":    {"see", "view", "observe"},
        "help":     {"assist", "aid", "support"},
        "assist":   {"help", "aid", "support"},
        "show":     {"display", "exhibit", "reveal"},
        "use":      {"utilize", "employ", "apply"},
        "want":     {"desire", "wish", "need"},
        "like":     {"enjoy", "love", "prefer"},
        "love":     {"like", "adore", "cherish"},
        "country":  {"nation"},

        # Generic
        "good":     {"great", "excellent", "fine", "nice", "wonderful"},
        "great":    {"good", "excellent", "wonderful", "fantastic"},
        "bad":      {"poor", "terrible", "awful", "horrible"},
        "house":    {"home", "residence", "dwelling"},
        "home":     {"house", "residence", "dwelling"},
        "car":      {"automobile", "vehicle"},
        "dog":      {"puppy", "hound", "canine"},
        "cat":      {"kitten", "feline"},
        "food":     {"meal", "cuisine", "dish"},
        "money":    {"cash", "currency", "funds"},
    }

    # Backpointer constants
    DIAG = "diag"  # match -> came from (i-1, j-1)
    UP   = "up"    # came from (i-1, j)
    LEFT = "left"  # came from (i, j-1)

    def __init__(self, synonyms: dict = None, use_wordnet: bool = True):
        """
        Args:
            synonyms: optional override mapping token -> iterable of synonyms.
                If None, the built-in DEFAULT_SYNONYMS is used.
            use_wordnet: If True and WordNet is available, augment with WordNet synonyms.
        """
        if synonyms is None:
            synonyms = self.DEFAULT_SYNONYMS.copy()
        else:
            synonyms = dict(synonyms)

        # Normalize: lowercase + sets, and build bidirectional mapping.
        self.synonyms = {}
        for word, syns in synonyms.items():
            w = word.lower()
            self.synonyms.setdefault(w, set()).update(s.lower() for s in syns)
        
        # Augment with WordNet if available
        self.use_wordnet = use_wordnet and HAS_WORDNET
        
        # Mirror for true bidirectionality.
        mirrored = {}
        for w, syns in self.synonyms.items():
            for s in syns:
                mirrored.setdefault(s, set()).add(w)
        for k, v in mirrored.items():
            self.synonyms.setdefault(k, set()).update(v)

    # ------------------------------------------------------------------
    # Matching predicate
    # ------------------------------------------------------------------
    def _get_wordnet_synonyms(self, word: str) -> set:
        """
        Retrieve synonyms from WordNet for a given word.
        
        Returns a set of lemma names across all synsets.
        """
        if not self.use_wordnet:
            return set()
        
        try:
            synsets = wordnet.synsets(word)
            synonyms = set()
            for synset in synsets:
                for lemma in synset.lemmas():
                    lem_name = lemma.name().replace('_', ' ').lower()
                    if lem_name != word.lower():
                        synonyms.add(lem_name)
            return synonyms
        except Exception:
            return set()

    def is_match(self, a: str, b: str) -> bool:
        """
        Return True if `a` equals `b` or they are explicit synonyms.
        Also checks WordNet synonyms if enabled.
        """
        a_lower = a.lower()
        b_lower = b.lower()
        
        if a_lower == b_lower:
            return True
        
        # Check hardcoded synonyms
        if a_lower in self.synonyms and b_lower in self.synonyms[a_lower]:
            return True
        if b_lower in self.synonyms and a_lower in self.synonyms[b_lower]:
            return True
        
        # Check WordNet synonyms
        if self.use_wordnet:
            # Cache WordNet lookups for performance
            if not hasattr(self, '_wordnet_cache'):
                self._wordnet_cache = {}
            
            if a_lower not in self._wordnet_cache:
                self._wordnet_cache[a_lower] = self._get_wordnet_synonyms(a_lower)
            if b_lower not in self._wordnet_cache:
                self._wordnet_cache[b_lower] = self._get_wordnet_synonyms(b_lower)
            
            a_wn_syns = self._wordnet_cache[a_lower]
            b_wn_syns = self._wordnet_cache[b_lower]
            
            if b_lower in a_wn_syns or a_lower in b_wn_syns:
                return True
        
        return False

    # ------------------------------------------------------------------
    # Core LCS DP routine
    # ------------------------------------------------------------------
    def compute(self, tokens_a: list, tokens_b: list) -> dict:
        """
        Compute synonym-aware LCS over two token lists.

        Returns:
            dict with keys:
                - score          : float, LCS length normalized by max(len_a, len_b)
                - lcs_length     : int
                - lcs_tokens     : list of aligned tokens (from sequence A)
                - dp_matrix      : (m+1) x (n+1) list-of-lists ints
                - backpointers   : (m+1) x (n+1) list-of-lists strings/None
                - path           : list of (i, j) coords representing the trace
                - match_cells    : list of (i, j) coords where a match was recorded
                                   (1-indexed, i.e. dp_matrix cells)
                - tokens_a       : echo of input (for the frontend)
                - tokens_b       : echo of input
        """
        m, n = len(tokens_a), len(tokens_b)

        # Initialise (m+1) x (n+1) zero matrix and a parallel backpointer grid.
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        bp = [[None] * (n + 1) for _ in range(m + 1)]
        match_cells = []

        # Fill the DP table.
        for i in range(1, m + 1):
            a_tok = tokens_a[i - 1]
            for j in range(1, n + 1):
                b_tok = tokens_b[j - 1]
                if self.is_match(a_tok, b_tok):
                    dp[i][j] = dp[i - 1][j - 1] + 1
                    bp[i][j] = self.DIAG
                    match_cells.append((i, j))
                else:
                    # Take the better of (up, left); ties prefer "up" for
                    # deterministic output.
                    if dp[i - 1][j] >= dp[i][j - 1]:
                        dp[i][j] = dp[i - 1][j]
                        bp[i][j] = self.UP
                    else:
                        dp[i][j] = dp[i][j - 1]
                        bp[i][j] = self.LEFT

        # Trace back through the backpointer grid to recover the alignment.
        path = []
        lcs_tokens = []
        i, j = m, n
        while i > 0 and j > 0:
            path.append((i, j))
            move = bp[i][j]
            if move == self.DIAG:
                lcs_tokens.append(tokens_a[i - 1])
                i -= 1
                j -= 1
            elif move == self.UP:
                i -= 1
            elif move == self.LEFT:
                j -= 1
            else:
                # Shouldn't happen with a populated grid, but be defensive.
                break
        path.reverse()
        lcs_tokens.reverse()

        lcs_length = dp[m][n]
        denom = max(m, n)
        score = (lcs_length / denom) if denom > 0 else 0.0

        return {
            "score": round(score, 4),
            "lcs_length": lcs_length,
            "lcs_tokens": lcs_tokens,
            "dp_matrix": dp,
            "backpointers": bp,
            "path": path,
            "match_cells": match_cells,
            "tokens_a": list(tokens_a),
            "tokens_b": list(tokens_b),
        }