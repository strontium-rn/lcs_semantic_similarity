/* =====================================================================
   LCS Semantic Similarity Dashboard - main.js
   Wires up the form, fetches /api/analyze, and renders the DP matrix.
   Vanilla JS, no frameworks.
   ===================================================================== */

(function () {
    "use strict";

    // ----------------------------------------------------------------------
    // DOM references
    // ----------------------------------------------------------------------
    const $ = (id) => document.getElementById(id);

    const els = {
        btn:        $("analyze_btn"),
        status:     $("status_text"),
        senA:       $("sentence_a"),
        senB:       $("sentence_b"),

        valExact:   $("val_exact"),
        valCosine:  $("val_cosine"),
        valLcs:     $("val_lcs"),

        barExactFill:  document.querySelector("#bar_exact .metric-bar-fill"),
        barCosineFill: document.querySelector("#bar_cosine .metric-bar-fill"),
        barLcsFill:    document.querySelector("#bar_lcs .metric-bar-fill"),

        timeExact:  $("time_exact"),
        timeCosine: $("time_cosine"),
        timeLcs:    $("time_lcs"),

        tokensA:    $("tokens_a"),
        tokensB:    $("tokens_b"),
        lcsTokens:  $("lcs_tokens"),

        dpWrap:     $("dp_matrix_wrap"),
    };

    // ----------------------------------------------------------------------
    // Helpers
    // ----------------------------------------------------------------------
    function setStatus(msg, kind) {
        els.status.textContent = msg;
        els.status.style.color =
            kind === "error" ? "var(--rose)" :
            kind === "ok"    ? "var(--emerald-bright)" :
                               "var(--text-3)";
    }

    function clearChildren(node) {
        while (node.firstChild) node.removeChild(node.firstChild);
    }

    function fmtPercent(v) {
        if (v === null || v === undefined || isNaN(v)) return "—";
        return (v * 100).toFixed(1) + "%";
    }

    function fmtMs(v) {
        if (v === null || v === undefined || isNaN(v)) return "—";
        return v.toFixed(3) + " ms";
    }

    function arrowGlyphFor(move) {
        // ↖ diagonal (match), ↑ up, ← left
        if (move === "diag") return "↖";
        if (move === "up")   return "↑";
        if (move === "left") return "←";
        return "";
    }

    function renderTokens(container, tokens) {
        clearChildren(container);
        if (!tokens || tokens.length === 0) {
            container.textContent = "—";
            return;
        }
        tokens.forEach((t) => {
            const span = document.createElement("span");
            span.className = "tok";
            span.textContent = t;
            container.appendChild(span);
        });
    }

    // ----------------------------------------------------------------------
    // Matrix rendering
    // ----------------------------------------------------------------------
    function renderDpMatrix(lcs) {
        clearChildren(els.dpWrap);

        const dp           = lcs.dp_matrix;
        const bp           = lcs.backpointers;
        const tokensA      = lcs.tokens_a;
        const tokensB      = lcs.tokens_b;
        const matchCells   = lcs.match_cells || [];
        const path         = lcs.path || [];

        if (!dp || dp.length === 0 || !dp[0]) {
            els.dpWrap.innerHTML =
                '<p class="empty-hint">No tokens to display ' +
                '(check your input sentences).</p>';
            return;
        }

        // Build O(1) lookup sets for highlights.
        const matchSet = new Set(matchCells.map(([i, j]) => i + "," + j));
        const pathSet  = new Set(path.map(([i, j]) => i + "," + j));

        const table = document.createElement("table");
        table.className = "dp-table";

        // --- Header row: corner + ∅ + tokensB ---
        const thead = document.createElement("thead");
        const headRow = document.createElement("tr");

        const corner = document.createElement("th");
        corner.className = "corner";
        corner.textContent = "DP";
        headRow.appendChild(corner);

        const emptyB = document.createElement("th");
        emptyB.textContent = "∅";
        emptyB.className = "corner";
        headRow.appendChild(emptyB);

        tokensB.forEach((tok) => {
            const th = document.createElement("th");
            th.className = "col-head";
            th.textContent = tok;
            headRow.appendChild(th);
        });
        thead.appendChild(headRow);
        table.appendChild(thead);

        // --- Body rows ---
        const tbody = document.createElement("tbody");
        for (let i = 0; i < dp.length; i++) {
            const tr = document.createElement("tr");

            // Row-head label cell
            const rh = document.createElement("th");
            if (i === 0) {
                rh.textContent = "∅";
                rh.className = "corner";
            } else {
                rh.textContent = tokensA[i - 1];
                rh.className = "row-head";
            }
            tr.appendChild(rh);

            // DP value cells
            for (let j = 0; j < dp[i].length; j++) {
                const td = document.createElement("td");
                const val = dp[i][j];
                const coord = i + "," + j;

                const isMatch = matchSet.has(coord);
                const isPath  = pathSet.has(coord);

                if (i === 0 || j === 0) {
                    td.classList.add("zero-cell");
                } else if (isMatch && isPath) {
                    td.classList.add("cell-both");
                } else if (isMatch) {
                    td.classList.add("cell-match");
                } else if (isPath) {
                    td.classList.add("cell-path");
                }

                // Value text
                const valSpan = document.createElement("span");
                valSpan.textContent = val;
                td.appendChild(valSpan);

                // Arrow glyph from the backpointer matrix (for non-border cells)
                if (i > 0 && j > 0) {
                    const arrow = document.createElement("span");
                    arrow.className = "cell-arrow";
                    arrow.textContent = arrowGlyphFor(bp[i][j]);
                    td.appendChild(arrow);
                }

                // Tooltip with coordinates for debugging / inspection.
                td.title =
                    "i=" + i + ", j=" + j +
                    "\nA=" + (i > 0 ? tokensA[i - 1] : "∅") +
                    "\nB=" + (j > 0 ? tokensB[j - 1] : "∅") +
                    "\nDP=" + val +
                    "\nmove=" + (bp[i][j] || "—");

                tr.appendChild(td);
            }
            tbody.appendChild(tr);
        }
        table.appendChild(tbody);
        els.dpWrap.appendChild(table);
    }

    // ----------------------------------------------------------------------
    // Reset / clear previous run
    // ----------------------------------------------------------------------
    function clearResults() {
        els.valExact.textContent  = "—";
        els.valCosine.textContent = "—";
        els.valLcs.textContent    = "—";

        els.barExactFill.style.width  = "0%";
        els.barCosineFill.style.width = "0%";
        els.barLcsFill.style.width    = "0%";

        els.timeExact.textContent  = "—";
        els.timeCosine.textContent = "—";
        els.timeLcs.textContent    = "—";

        els.tokensA.textContent   = "—";
        els.tokensB.textContent   = "—";
        els.lcsTokens.textContent = "—";

        els.dpWrap.innerHTML =
            '<p class="empty-hint">Run an analysis to see the dynamic ' +
            'programming grid and the highlighted back-pointer trace.</p>';
    }

    // ----------------------------------------------------------------------
    // Apply API payload to the UI
    // ----------------------------------------------------------------------
    function applyPayload(data) {
        const s = data.scores || {};
        const t = data.runtimes_ms || {};

        // Scores
        els.valExact.textContent  = fmtPercent(s.exact_match);
        els.valCosine.textContent = fmtPercent(s.cosine_tfidf);
        els.valLcs.textContent    = fmtPercent(s.lcs_hybrid);

        els.barExactFill.style.width  = ((s.exact_match  || 0) * 100).toFixed(1) + "%";
        els.barCosineFill.style.width = ((s.cosine_tfidf || 0) * 100).toFixed(1) + "%";
        els.barLcsFill.style.width    = ((s.lcs_hybrid   || 0) * 100).toFixed(1) + "%";

        // Timings
        els.timeExact.textContent  = fmtMs(t.exact_match);
        els.timeCosine.textContent = fmtMs(t.cosine_tfidf);
        els.timeLcs.textContent    = fmtMs(t.lcs_hybrid);

        // Tokens
        renderTokens(els.tokensA, (data.tokens || {}).a_clean);
        renderTokens(els.tokensB, (data.tokens || {}).b_clean);
        renderTokens(els.lcsTokens, (data.lcs || {}).tokens);

        // DP matrix
        renderDpMatrix(data.lcs || {});
    }

    // ----------------------------------------------------------------------
    // Form submission handler
    // ----------------------------------------------------------------------
    async function runAnalysis(e) {
        if (e && e.preventDefault) e.preventDefault();

        const sentenceA = (els.senA.value || "").trim();
        const sentenceB = (els.senB.value || "").trim();

        if (!sentenceA || !sentenceB) {
            setStatus("Both sentences are required.", "error");
            return;
        }

        clearResults();
        setStatus("Running pipeline…", "info");
        els.btn.disabled = true;

        try {
            const resp = await fetch("/api/analyze", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    sentence_a: sentenceA,
                    sentence_b: sentenceB,
                }),
            });

            const payload = await resp.json();

            if (!resp.ok) {
                const msg = (payload && payload.error) || ("HTTP " + resp.status);
                setStatus("Error: " + msg, "error");
                return;
            }

            applyPayload(payload);
            setStatus("Analysis complete.", "ok");
        } catch (err) {
            console.error(err);
            setStatus("Network error: " + (err.message || err), "error");
        } finally {
            els.btn.disabled = false;
        }
    }

    // ----------------------------------------------------------------------
    // Init
    // ----------------------------------------------------------------------
    document.addEventListener("DOMContentLoaded", () => {
        els.btn.addEventListener("click", runAnalysis);

        // Ctrl/Cmd + Enter inside either textarea triggers analysis.
        [els.senA, els.senB].forEach((ta) => {
            ta.addEventListener("keydown", (ev) => {
                if ((ev.ctrlKey || ev.metaKey) && ev.key === "Enter") {
                    runAnalysis(ev);
                }
            });
        });

        setStatus("Idle. Press “Analyze Text” to begin.", "info");
    });
})();