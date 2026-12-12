# NetAssist AI — Intelligent Network Troubleshooting Assistant

**NetAssist AI** is an AI/ML-powered Network Operations Center (NOC) support assistant built with **Python**, **Scikit-learn**, **Streamlit**, **Plotly**, and **SQLite**. It understands network connectivity problems described in natural language, classifies issues into 8 core networking categories, evaluates user-supplied diagnostic data passively, generates hypothesis-driven root causes, retrieves step-by-step troubleshooting procedures via TF-IDF + cosine similarity, and tracks troubleshooting sessions over time.

---

## Key Features

- **Natural Language Issue Classification (`TF-IDF` + `Logistic Regression` vs. `Multinomial Naive Bayes`):** Classifies problems across 8 networking domains (`DNS Issue`, `DHCP Issue`, `Routing Issue`, `Connectivity Issue`, `Firewall Issue`, `VPN Issue`, `VLAN Issue`, `Performance Issue`) with calibrated probability confidence scores.
- **Intelligent Root Cause Hypotheses:** Combines predicted category and diagnostic observations into ranked possible causes (never presented as confirmed diagnoses without verification).
- **TF-IDF + Cosine Similarity Recommendation Engine:** Retrieves curated NOC procedures from `data/troubleshooting_knowledge.json` with Category, Possible Root Cause, Diagnostic Check, Expected Result, Recommended Next Step, and Technical Explanation.
- **Passive Diagnostic Information Analyzer:** Analyzes manually entered IP addresses (detecting APIPA `169.254.x.x`, loopback, RFC 1918), Default Gateway, DNS Server, Ping, Traceroute, `nslookup`, and VPN status without executing unauthorized or intrusive network scans.
- **Grounded AI Explanation Assistant:** Answers follow-up networking questions (`What is DNS?`, `TCP vs. UDP`, `Layer 2 vs. Layer 3`, etc.) strictly grounded in the local knowledge base, with optional OpenAI API enhancement.
- **SQLite Session History & Analytics Dashboard:** Persists sessions, user feedback (`Helpful` / `Not Helpful`), and structured Markdown report downloads, driving real-time Plotly KPIs on the Overview page.
- **Knowledge Base & Network Concepts Hub:** Searchable troubleshooting articles and concise guides for OSI Model, TCP/IP, DNS, DHCP, NAT, VLAN, Routing, Switching, Firewalls, and VPNs.

---

## Project Architecture

```text
TroublehsootAI/
├── app.py                              # Streamlit entry point & SaaS sidebar navigation
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
├── .streamlit/config.toml              # Dark navy SaaS theme configuration
├── assets/
│   ├── logo.png                        # NetAssist AI brand icon
│   └── styles.css                      # Custom dark navy + blue/violet SaaS CSS
├── data/
│   ├── network_issues.csv              # 240 unique labeled training/test descriptions
│   ├── troubleshooting_knowledge.json  # 23 structured NOC troubleshooting articles
│   ├── network_concepts.json           # 10 foundational networking concept guides
│   └── netassist_history.db            # SQLite session history (created at runtime)
├── models/
│   ├── classifier.pkl                  # Trained production classifier (Logistic Regression)
│   ├── tfidf_vectorizer.pkl            # Fitted TF-IDF vectorizer (2,190 n-gram features)
│   └── evaluation_metrics.json         # Held-out test evaluation & confusion matrix
├── pages/
│   ├── overview.py                     # NOC Overview dashboard & live SQLite KPIs
│   ├── troubleshooter.py               # AI workspace, diagnostics, & follow-up Q&A
│   ├── knowledge_base.py               # Searchable & filterable troubleshooting articles
│   ├── history.py                      # Searchable session history & feedback editor
│   ├── network_concepts.py             # Core networking concepts learning cards
│   └── settings.py                     # Evaluation metrics, confusion matrix, & controls
├── src/
│   ├── ai/
│   │   ├── vectorizer.py               # Networking-aware preprocessor & TF-IDF factory
│   │   ├── classifier.py               # Training, model comparison, & inference wrapper
│   │   ├── recommendation_engine.py    # Cosine-similarity KB retriever & search
│   │   ├── assistant.py                # Grounded explanation assistant (+ optional LLM)
│   │   └── engine.py                   # Unified NetAssistEngine facade & report export
│   ├── troubleshooting/
│   │   ├── diagnostic_analyzer.py      # Passive diagnostic input parser & analyzer
│   │   └── root_cause.py               # Hypothesis-framed root cause generator
│   ├── database/
│   │   ├── db.py                       # Managed SQLite connection & schema setup
│   │   └── history.py                  # Session CRUD & live dashboard aggregations
│   └── utils/
│       └── helpers.py                  # Cached engine loaders, CSS injection, HTML escape
└── tests/
    ├── test_classifier.py              # Classifier, diagnostic, history, & scenario tests
    └── test_recommendations.py         # Recommendation engine & assistant unit tests
```

---

## ML Pipeline & Held-Out Model Evaluation

To prevent data leakage, `data/network_issues.csv` (240 unique, deduplicated problem descriptions across 8 balanced classes) is split with a stratified 80/20 train/test split (`train = 192`, `test = 48`). The `TfidfVectorizer` (`ngram_range=(1, 2)`, `sublinear_tf=True`, preserving tokens such as `169.254`, `802.1q`, and `0.0.0.0/0`) is fit **strictly on the training split**.

| Model | Accuracy | Precision (Weighted) | Recall (Weighted) | F1-Score (Weighted) | F1-Score (Macro) |
|---|---|---|---|---|---|
| **Logistic Regression** *(Selected)* | **85.42%** | **87.65%** | **85.42%** | **85.59%** | **85.59%** |
| Multinomial Naive Bayes | 83.33% | 86.16% | 83.33% | 83.42% | 83.42% |

### Why These Algorithms & Metrics?
- **TF-IDF:** Converts unstructured problem descriptions into sparse weighted n-gram vectors, down-weighting common English words while emphasizing discriminative networking signals (`nxdomain`, `169.254`, `802.1q`, `ike`, `latency`).
- **Logistic Regression vs. Multinomial Naive Bayes:** Naive Bayes assumes conditional feature independence and provides a strong baseline for text. Logistic Regression learns discriminative weights across correlated bigrams (e.g., `"ping gateway"` vs. `"cannot access"`), achieving higher macro-F1 (`85.59%` vs. `83.42%`) and well-calibrated probabilities.
- **Precision, Recall, F1, & Confusion Matrix:** Accuracy alone can hide class-specific weaknesses. Tracking per-class precision/recall and the confusion matrix reveals subtle overlaps (e.g., `Connectivity Issue` vs. `Routing Issue` or `VLAN Issue`) without guessing.

---

## Setup & Running Locally

### 1. Activate Virtual Environment & Install Dependencies
```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. (Optional) Retrain & Evaluate the ML Classifier
```powershell
python -m src.ai.classifier
```

### 3. Run Unit & Scenario Tests
```powershell
python -m unittest discover -s tests -v
```

### 4. Launch the Streamlit Application
```powershell
streamlit run app.py
```

---

## Technical Interview Talking Points

1. **Zero Data Leakage:** Explain why `TfidfVectorizer.fit_transform()` runs only on `X_train` and `.transform()` runs on `X_test`.
2. **Separation of Concerns:** Explain why `src/ai/`, `src/troubleshooting/`, and `src/database/` are decoupled from Streamlit UI files in `pages/`.
3. **Hybrid AI + Domain Rules:** ML handles fuzzy natural-language classification, cosine similarity retrieves structured NOC playbooks, and deterministic passive diagnostic rules catch explicit technical signals like APIPA (`169.254.0.0/16`).
4. **Safety & Grounding:** NetAssist AI never performs unauthorized active network scanning and always frames root causes as verifiable hypotheses rather than confirmed facts.
