"""
Flask application for the LCS Semantic Similarity dashboard.

Routes:
    GET  /              -> renders the dashboard (templates/index.html)
    POST /api/analyze   -> accepts {"sentence_a": "...", "sentence_b": "..."}
                           and returns a JSON payload with cleaned tokens,
                           the three similarity scores, the DP matrix,
                           backpointers, traced path, match cells, and
                           per-method runtimes in milliseconds.
"""

from flask import Flask, jsonify, render_template, request

from core import (
    LCSEngine,
    Preprocessor,
    cosine_similarity_tfidf,
    exact_keyword_match,
    time_execution,
)


app = Flask(__name__)

# Single shared instances - both are stateless and thread-safe for reads.
PREPROCESSOR = Preprocessor(use_nltk_stopwords=False)
LCS_ENGINE = LCSEngine()


@app.route("/", methods=["GET"])
def index():
    """Serve the dashboard."""
    return render_template("index.html")


@app.route("/api/analyze", methods=["POST"])
def analyze():
    """Run the full similarity pipeline on the two input sentences."""
    payload = request.get_json(silent=True) or {}
    sentence_a = payload.get("sentence_a", "") or ""
    sentence_b = payload.get("sentence_b", "") or ""

    if not sentence_a.strip() or not sentence_b.strip():
        return jsonify({
            "error": "Both 'sentence_a' and 'sentence_b' must be non-empty strings."
        }), 400

    # ------------------------------------------------------------------
    # 1. Preprocess (we keep stopwords for the DP visual so users can
    #    see all tokens, but drop them for the metric sub-calls to give
    #    cleaner, semantically-focused numbers).
    # ------------------------------------------------------------------
    tokens_a_full = PREPROCESSOR.tokenize(sentence_a)
    tokens_b_full = PREPROCESSOR.tokenize(sentence_b)

    tokens_a = PREPROCESSOR.remove_stopwords(tokens_a_full)
    tokens_b = PREPROCESSOR.remove_stopwords(tokens_b_full)

    # Guarantee non-empty token lists (fallback to the full tokens if
    # stopword removal stripped everything).
    if not tokens_a:
        tokens_a = tokens_a_full
    if not tokens_b:
        tokens_b = tokens_b_full

    # ------------------------------------------------------------------
    # 2. Run each metric inside the timing wrapper.
    # ------------------------------------------------------------------
    exact_score, exact_ms = time_execution(
        exact_keyword_match, tokens_a, tokens_b
    )
    cosine_score, cosine_ms = time_execution(
        cosine_similarity_tfidf, tokens_a, tokens_b
    )
    lcs_result, lcs_ms = time_execution(
        LCS_ENGINE.compute, tokens_a, tokens_b
    )

    # ------------------------------------------------------------------
    # 3. Build the response.
    # ------------------------------------------------------------------
    response = {
        "input": {
            "sentence_a": sentence_a,
            "sentence_b": sentence_b,
        },
        "tokens": {
            "a_full": tokens_a_full,
            "b_full": tokens_b_full,
            "a_clean": tokens_a,
            "b_clean": tokens_b,
        },
        "scores": {
            "exact_match": exact_score,
            "cosine_tfidf": cosine_score,
            "lcs_hybrid": lcs_result["score"],
        },
        "lcs": {
            "length": lcs_result["lcs_length"],
            "tokens": lcs_result["lcs_tokens"],
            "dp_matrix": lcs_result["dp_matrix"],
            "backpointers": lcs_result["backpointers"],
            "path": lcs_result["path"],
            "match_cells": lcs_result["match_cells"],
            "tokens_a": lcs_result["tokens_a"],
            "tokens_b": lcs_result["tokens_b"],
        },
        "runtimes_ms": {
            "exact_match": exact_ms,
            "cosine_tfidf": cosine_ms,
            "lcs_hybrid": lcs_ms,
        },
    }

    return jsonify(response)


if __name__ == "__main__":
    # Debug=True for development; flip to False in production.
    app.run(host="127.0.0.1", port=5000, debug=True)