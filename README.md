# 🧠 MediExtract — NLP Intelligence Suite

A comprehensive Natural Language Processing application built with Python and Streamlit.

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download NLP models (one-time setup)
python setup_nltk.py

# 3. Launch the app
streamlit run app.py
```

---

## 📦 Project Structure

```
MediExtract/
├── app.py           ← Streamlit GUI (all 14 modules)
├── nlp_engine.py    ← All NLP algorithms (pure Python)
├── requirements.txt ← Dependencies
├── setup_nltk.py    ← One-time NLTK/spaCy download
└── README.md        ← This file
```

---

## 🔬 NLP Modules Covered

| Module | Topics |
|--------|--------|
| **POS Tagging** | Penn Treebank tagset, token annotation, tag frequency |
| **Syntactic Parsing** | Constituency trees, chunk parsing, CKY algorithm, ambiguity |
| **CFG & PCFG** | Context-free rules, probabilistic grammars, nonterminal splitting |
| **Dependency Grammar** | Head-dependent relations, typed deps, dependency trees |
| **HMM / Viterbi** | Markov chains, forward algorithm, Viterbi decoding, Baum-Welch |
| **Named Entity Recognition** | PERSON, ORG, GPE, DATE, MONEY, PERCENT, TIME, QUANTITY |
| **Event Extraction** | Trigger detection, argument role labeling, event types |
| **Relation Extraction** | Subject-relation-object triples, pattern-based detection |
| **Temporal Processing** | TIMEX3, date/time/duration/relative expression normalization |
| **Template Filling** | MUC-style slot filling for event & entity templates |
| **Question Answering** | Entity-aware extractive QA with confidence scoring |
| **Coreference Resolution** | Pronoun-to-entity chain building |
| **Sentiment Analysis** | Lexicon-based polarity scoring, sentence-level analysis |
| **Text Summarization** | TF-IDF, lead-based, and keyword-based extractive summarization |

---

## 🛠️ Technical Details

### NLP Engine (`nlp_engine.py`)

All algorithms are implemented from scratch in pure Python with graceful
fallbacks to NLTK/spaCy when available:

- **`POSTagger`** — Rule-based tagger using Penn Treebank tags (word lists + suffix heuristics)
- **`HMMTagger`** — Full HMM with Viterbi, Forward Algorithm, emission/transition matrices
- **`PCFGParser`** — Constituency trees, NP/VP chunking, CKY demo, PCFG rule extraction
- **`DependencyParser`** — spaCy-backed (fallback: rule-based head-finding)
- **`InformationExtractor`** — Regex NER + gazetteer lookup + event trigger detection
- **`RelationExtractor`** — Pattern-based SRO triple extraction
- **`TemporalExtractor`** — TIMEX3-style normalization
- **`QASystem`** — Extractive QA with entity-aware answer selection
- **`CorefResolver`** — Pronoun-based coreference chains
- **`SentimentAnalyzer`** — Lexicon-based with negation + intensifier handling
- **`TextSummarizer`** — TF-IDF extractive summarizer

### Key Algorithms

#### Viterbi Algorithm (O(T·N²))
```
V[0][s] = π[s] · B[s][o₀]
V[t][s] = max_prev(V[t-1][prev] · A[prev][s]) · B[s][oₜ]
```

#### CKY Parsing (O(n³·|G|))
```
for span (i,j) in bottom-up order:
    for split k in [i, j):
        for rule A→BC:
            if B in chart[i][k] and C in chart[k][j]:
                add A to chart[i][j]
```

#### TF-IDF Sentence Scoring
```
TF(w,s)  = freq(w,s) / |s|
IDF(w)   = log(N / df(w))
score(s) = Σ TF(w,s) · IDF(w)
```

---

## 📚 Theory Covered

### Syntactic Parsing
- Formal Grammars of English (Constituency, CFG)
- Parsing as Search & Ambiguity
- Dynamic Programming (CKY)
- Probabilistic CFGs (PCFG)
- Probabilistic CKY Parsing
- Learning PCFG Rule Probabilities
- Splitting & Merging Nonterminals
- Lexicalized CFGs
- Dependency Grammars
- Evaluating Parsers

### Hidden Markov Models
- Markov Chains & HMM Definition
- Forward Algorithm (Likelihood)
- Viterbi Algorithm (Decoding)
- Forward-Backward / Baum-Welch (Training)

### Information Extraction
- Named Entity Recognition (NER)
- Event & Relation Extraction
- Relation Detection & Classification
- Temporal Processing (TIMEX3)
- Template Filling (Slot Filling)
- Question Answering Systems
- Coreference Resolution
- Sentiment Analysis
- Text Summarization

---

## 🎨 Design

- **Font**: Syne (headers) + Space Mono (code/data)
- **Theme**: Dark cyberpunk with gradient accents
- **Color palette**: Slate-900 background, Sky-400/Violet-400/Pink-400 accents

---

## ⚙️ VS Code Setup

1. Install the **Python** and **Pylance** extensions
2. Open the `MediExtract/` folder in VS Code
3. Select Python interpreter: `Ctrl+Shift+P` → "Python: Select Interpreter"
4. Open terminal and run: `streamlit run app.py`
5. The app opens at `http://localhost:8501`

---

*MediExtract — Advanced NLP Suite | Python + Streamlit*
