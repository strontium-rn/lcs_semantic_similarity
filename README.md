# Sentence Similarity Analysis using Longest Common Subsequence (LCS) and Semantic Matching

### 🎓 Course Module: COMP314 — Algorithm and Complexity
A lightweight, deterministic Natural Language Processing (NLP) framework designed to analyze sentence structural similarity and semantic alignment using classical Dynamic Programming techniques rather than resource-intensive deep learning models.

---

## 👥 Project Team Members
* **Aarya Pathak**
* **Soham Aryal**
* **Bivamshu Khadka**
* **Rupak Raj Karki**
* **Aaditya Yadav**

---

## 📌 Project Overview
Modern NLP pipelines rely heavily on deep learning Transformer configurations (such as BERT or GPT), which present steep computational bottlenecks due to massive RAM demands, high processing latency, and strict hardware requirements. 

This project implements a resource-optimized, lightweight alternative. By utilizing a modified **Longest Common Subsequence (LCS)** algorithm built via **Dynamic Programming (DP)**, the engine computes similarity scores while fundamentally respecting sentence structure, syntax timelines, and word order. To bridge the gap between pure mathematics and human language nuances, the system injects a **Semantic Bridge Layer** that maps word-level synonyms (e.g., *boy* ↔ *child*) directly inside the dynamic matrix evaluation step.

---

## 🛠️ Key Architectural Features
1. **Deterministic Text Preprocessing:** Custom pipeline handling tokenization, case-normalization, and localized stopword filtering.
2. **Hybrid LCS Core Engine:** Traditional DP matrix configuration updated with custom relational lexicon rules to evaluate structural flow alongside context synonyms.
3. **Multi-Paradigm Benchmarking:** Native mathematical calculations contrasting our hybrid model against **Exact Keyword Overlaps** and syntactic **Cosine Similarity (via TF-IDF)** without using abstract external machine learning libraries.
4. **Interactive Analytical Dashboard:** A dark-themed web interface rendering a live, color-coded HTML DP Matrix that traces cell scoring computations and optimal alignment back-pointer tracks dynamically.

---

## 📂 Repository File Directory Map
Ensure your local project workspace is structured as follows:

```text
lcs-semantic-similarity/
├── app.py                      # Flask Application Server & API Routes
├── requirements.txt            # System Project Dependencies
├── README.md                   # Project Documentation Documentation
├── core/
│   ├── __init__.py             # Package Initialization
│   ├── preprocessor.py         # Text Tokenizer & Stopword Engine
│   ├── lcs_engine.py           # DP Matrix Core Engine & Synonym Map
│   └── metrics.py              # Benchmarking Mathematics & Timers
├── static/
│   ├── css/
│   │   └── style.css           # UI Tech-Dashboard Stylesheet
│   └── js/
│       └── main.js             # Matrix Renderer & DOM Async Engine
└── templates/
    └── index.html              # Frontend Matrix Visualizer GUI