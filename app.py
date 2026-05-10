"""
MediExtract — Advanced NLP Information Extraction System
Streamlit GUI Application
Run: streamlit run app.py
"""

import streamlit as st
import sys, os

# ── page config (MUST be first Streamlit call) ──────────────────────────────
st.set_page_config(
    page_title="MediExtract · NLP Suite",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── inject custom CSS ────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
    background: #0a0e1a;
    color: #e8eaf0;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1120 0%, #101828 100%);
    border-right: 1px solid #1e2a3a;
}

/* Main header */
.medi-header {
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    font-size: 2.6rem;
    background: linear-gradient(135deg, #38bdf8 0%, #818cf8 50%, #f472b6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    letter-spacing: -1px;
    margin-bottom: 0.2rem;
}

.medi-sub {
    font-family: 'Space Mono', monospace;
    font-size: 0.78rem;
    color: #475569;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 2rem;
}

/* Cards */
.nlp-card {
    background: linear-gradient(135deg, #111827 0%, #0f172a 100%);
    border: 1px solid #1e293b;
    border-radius: 12px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1rem;
    position: relative;
    overflow: hidden;
}

.nlp-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, #38bdf8, #818cf8, #f472b6);
}

.section-title {
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    font-size: 1.1rem;
    color: #38bdf8;
    letter-spacing: 0.5px;
    margin-bottom: 0.8rem;
}

/* Token badges */
.token-badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 20px;
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    font-weight: 700;
    margin: 2px 3px;
    letter-spacing: 0.5px;
}

.badge-NOUN   { background:#1e3a5f; color:#7dd3fc; border:1px solid #2563eb; }
.badge-VERB   { background:#3b1f5e; color:#c4b5fd; border:1px solid #7c3aed; }
.badge-ADJ    { background:#1a3a2a; color:#6ee7b7; border:1px solid #059669; }
.badge-ADV    { background:#3a2a10; color:#fcd34d; border:1px solid #d97706; }
.badge-PROPN  { background:#3a1a1a; color:#fca5a5; border:1px solid #dc2626; }
.badge-NUM    { background:#1a2a3a; color:#93c5fd; border:1px solid #3b82f6; }
.badge-PUNCT  { background:#1e1e1e; color:#6b7280; border:1px solid #374151; }
.badge-DET    { background:#2a2a1a; color:#d4d4aa; border:1px solid #6b6b2a; }
.badge-PRON   { background:#2a1a2a; color:#d8b4fe; border:1px solid #9333ea; }
.badge-ADP    { background:#1a2a2a; color:#5eead4; border:1px solid #14b8a6; }
.badge-CONJ   { background:#2a1e10; color:#fdba74; border:1px solid #ea580c; }
.badge-OTHER  { background:#1a1a1a; color:#9ca3af; border:1px solid #374151; }

/* NER entity */
.ner-entity {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 12px;
    border-radius: 6px;
    font-family: 'Space Mono', monospace;
    font-size: 0.72rem;
    margin: 3px 4px;
    font-weight: 700;
}

.ner-PERSON   { background:#7c2d12; color:#fed7aa; border:1px solid #ea580c; }
.ner-ORG      { background:#1e3a5f; color:#bae6fd; border:1px solid #0284c7; }
.ner-GPE      { background:#14532d; color:#bbf7d0; border:1px solid #16a34a; }
.ner-DATE     { background:#312e81; color:#c7d2fe; border:1px solid #6366f1; }
.ner-MONEY    { background:#713f12; color:#fde68a; border:1px solid #ca8a04; }
.ner-PERCENT  { background:#1a2e1a; color:#86efac; border:1px solid #22c55e; }
.ner-TIME     { background:#1e1b4b; color:#a5b4fc; border:1px solid #818cf8; }
.ner-LOC      { background:#0f2e1a; color:#6ee7b7; border:1px solid #10b981; }
.ner-FAC      { background:#2d1b4e; color:#e9d5ff; border:1px solid #a855f7; }
.ner-PRODUCT  { background:#1c1917; color:#d4d4d4; border:1px solid #78716c; }
.ner-DEFAULT  { background:#111827; color:#d1d5db; border:1px solid #374151; }

/* Tree display */
.tree-container {
    font-family: 'Space Mono', monospace;
    font-size: 0.75rem;
    background: #050810;
    border: 1px solid #1e293b;
    border-radius: 8px;
    padding: 1rem;
    overflow-x: auto;
    white-space: pre;
    color: #94a3b8;
    line-height: 1.6;
}

.tree-NP  { color: #7dd3fc; }
.tree-VP  { color: #c4b5fd; }
.tree-PP  { color: #6ee7b7; }
.tree-S   { color: #f472b6; }

/* HMM state */
.hmm-state {
    background: linear-gradient(135deg, #0f172a, #1e293b);
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 0.8rem 1rem;
    margin: 4px 0;
    font-family: 'Space Mono', monospace;
    font-size: 0.72rem;
}

/* Metric pill */
.metric-pill {
    display: inline-block;
    background: linear-gradient(135deg, #1e3a5f, #1e2a4a);
    border: 1px solid #2563eb;
    border-radius: 50px;
    padding: 6px 18px;
    font-family: 'Space Mono', monospace;
    font-size: 0.8rem;
    color: #93c5fd;
    margin: 4px;
    font-weight: 700;
}

/* Sidebar nav */
.sidebar-nav-item {
    padding: 10px 14px;
    border-radius: 8px;
    margin: 3px 0;
    cursor: pointer;
    font-size: 0.88rem;
    font-weight: 600;
    color: #94a3b8;
    transition: all 0.2s;
}

/* Probability bar */
.prob-bar-outer {
    background: #1e293b;
    border-radius: 4px;
    height: 8px;
    width: 100%;
    margin: 4px 0 8px;
    overflow: hidden;
}

.prob-bar-inner {
    height: 100%;
    border-radius: 4px;
    background: linear-gradient(90deg, #38bdf8, #818cf8);
    transition: width 0.5s ease;
}

/* Relation chip */
.rel-chip {
    display: inline-block;
    background: #0f2e3a;
    border: 1px solid #0e7490;
    border-radius: 6px;
    padding: 5px 14px;
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    color: #7dd3fc;
    margin: 3px;
}

/* Event box */
.event-box {
    background: linear-gradient(135deg, #1a0f2e, #0f172a);
    border: 1px solid #6d28d9;
    border-radius: 10px;
    padding: 12px 16px;
    margin: 6px 0;
}

/* PCFG rule */
.pcfg-rule {
    font-family: 'Space Mono', monospace;
    font-size: 0.73rem;
    color: #a5b4fc;
    padding: 3px 8px;
    border-left: 2px solid #4f46e5;
    margin: 2px 0;
}

/* Scrollbar */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #0a0e1a; }
::-webkit-scrollbar-thumb { background: #1e293b; border-radius: 3px; }

/* Streamlit overrides */
.stButton > button {
    background: linear-gradient(135deg, #1d4ed8, #7c3aed);
    color: white;
    border: none;
    border-radius: 8px;
    padding: 0.6rem 1.8rem;
    font-family: 'Syne', sans-serif;
    font-weight: 700;
    font-size: 0.9rem;
    letter-spacing: 0.5px;
    transition: all 0.2s;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #2563eb, #8b5cf6);
    box-shadow: 0 0 20px rgba(99,102,241,0.4);
}

.stTextArea textarea {
    background: #050810 !important;
    border: 1px solid #1e293b !important;
    color: #e2e8f0 !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.8rem !important;
    border-radius: 8px !important;
}

.stSelectbox > div > div {
    background: #0f172a !important;
    border: 1px solid #1e293b !important;
    color: #e2e8f0 !important;
}

div[data-testid="stMetricValue"] {
    font-family: 'Space Mono', monospace;
    color: #38bdf8;
}

.stTabs [data-baseweb="tab-list"] {
    background: #0a0e1a;
    border-bottom: 1px solid #1e293b;
}

.stTabs [data-baseweb="tab"] {
    font-family: 'Syne', sans-serif;
    font-weight: 600;
    color: #64748b;
}

.stTabs [aria-selected="true"] {
    color: #38bdf8 !important;
    border-bottom: 2px solid #38bdf8;
}

hr { border-color: #1e293b !important; }

.stAlert {
    background: #0f172a !important;
    border: 1px solid #1e293b !important;
    border-radius: 8px !important;
}

/* Info boxes */
.info-box {
    background: #0c1a2e;
    border: 1px solid #1e3a5f;
    border-left: 3px solid #38bdf8;
    border-radius: 6px;
    padding: 10px 14px;
    font-size: 0.82rem;
    color: #94a3b8;
    margin: 8px 0;
}
</style>
""", unsafe_allow_html=True)

# ── imports (graceful degradation if packages not installed) ─────────────────
try:
    import nltk
    from nltk import pos_tag, word_tokenize, ne_chunk, CFG, ChartParser
    from nltk.tree import Tree
    from nltk.chunk import RegexpParser
    from nltk.corpus import stopwords
    NLTK_OK = True
except ImportError:
    NLTK_OK = False

try:
    import spacy
    SPACY_OK = True
except ImportError:
    SPACY_OK = False

import re, math, json
from collections import defaultdict, Counter
import pandas as pd

# ── import our NLP modules ───────────────────────────────────────────────────
from nlp_engine import (
    NLPEngine,
    POSTagger,
    HMMTagger,
    PCFGParser,
    InformationExtractor,
    DependencyParser,
    TemporalExtractor,
    RelationExtractor,
    QASystem,
    CorefResolver,
    SentimentAnalyzer,
    TextSummarizer,
)

# ── session state ────────────────────────────────────────────────────────────
if "engine" not in st.session_state:
    st.session_state.engine = NLPEngine()
if "history" not in st.session_state:
    st.session_state.history = []

engine = st.session_state.engine

# ── SIDEBAR ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 1rem 0 0.5rem;">
        <div style="font-family:'Syne',sans-serif; font-weight:800; font-size:1.6rem;
                    background:linear-gradient(135deg,#38bdf8,#818cf8,#f472b6);
                    -webkit-background-clip:text; -webkit-text-fill-color:transparent;
                    background-clip:text; letter-spacing:-0.5px;">
            🧠 MediExtract
        </div>
        <div style="font-family:'Space Mono',monospace; font-size:0.65rem;
                    color:#475569; letter-spacing:2px; margin-top:4px;">
            NLP INTELLIGENCE SUITE
        </div>
    </div>
    <hr>
    """, unsafe_allow_html=True)

    module = st.selectbox("🔬 Select Module", [
        "🏠 Dashboard",
        "🏷️ POS Tagging",
        "🌳 Syntactic Parsing",
        "📐 CFG & PCFG",
        "🔗 Dependency Grammar",
        "🎲 HMM / Viterbi",
        "🧩 Named Entity Recognition",
        "⚡ Event Extraction",
        "🔄 Relation Extraction",
        "🕐 Temporal Processing",
        "📋 Template Filling",
        "❓ Question Answering",
        "🔗 Coreference Resolution",
        "💬 Sentiment Analysis",
        "📝 Text Summarization",
        "📊 Full Pipeline",
    ])

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("""
    <div class="info-box">
    <b style="color:#38bdf8;">About MediExtract</b><br>
    A comprehensive NLP suite covering syntactic parsing, HMMs, information extraction,
    POS tagging and more — built with NLTK & spaCy.
    </div>
    """, unsafe_allow_html=True)

    # Sample texts
    st.markdown("**📄 Sample Texts**")
    sample = st.selectbox("Load sample", [
        "Custom Input",
        "Medical Report",
        "News Article",
        "Scientific Abstract",
        "Legal Document",
    ])

    SAMPLES = {
        "Medical Report": (
            "Patient John Smith, aged 45, was admitted to St. Mary's Hospital in London "
            "on March 15, 2024 with severe chest pain. Dr. Emily Johnson prescribed 100mg "
            "of Aspirin daily. The ECG showed atrial fibrillation. Blood pressure was "
            "140/90 mmHg. Follow-up appointment is scheduled for April 10, 2024 at 9:00 AM."
        ),
        "News Article": (
            "Apple Inc. CEO Tim Cook announced on Tuesday that the company will invest "
            "$1.5 billion in a new research facility in Austin, Texas. The facility, "
            "expected to open in January 2025, will employ over 5,000 engineers. "
            "Microsoft and Google have also announced similar expansions in the US."
        ),
        "Scientific Abstract": (
            "Researchers at MIT discovered a novel protein-folding algorithm that reduces "
            "computation time by 60%. The study, published in Nature on February 28, 2024, "
            "demonstrates that AlphaFold-3 outperforms previous models by 35%. "
            "Professor Sarah Chen led the team of 12 scientists over three years."
        ),
        "Legal Document": (
            "On January 1, 2024, XYZ Corporation signed a contract worth $50 million with "
            "ABC Ltd. based in New York. The agreement stipulates that deliverables must be "
            "completed by December 31, 2024. Failure to comply will result in a penalty "
            "of $500,000 per month. Judge Robert Williams will oversee any disputes."
        ),
    }

# ── MAIN CONTENT ─────────────────────────────────────────────────────────────
st.markdown("""
<div class="medi-header">🧠 MediExtract</div>
<div class="medi-sub">Natural Language Processing Intelligence Suite</div>
""", unsafe_allow_html=True)

# Text input
default_text = SAMPLES.get(sample, "") if sample != "Custom Input" else ""
input_text = st.text_area(
    "📝 Input Text",
    value=default_text or "Apple Inc. CEO Tim Cook visited London on March 15, 2024. He met with Dr. Emily Watson at Oxford University to discuss a $2.5 billion AI research grant. The event was attended by 500 scientists from 30 countries.",
    height=120,
    placeholder="Enter or paste text for NLP analysis...",
)

col_btn1, col_btn2, col_btn3, _ = st.columns([1, 1, 1, 4])
with col_btn1:
    analyze_btn = st.button("⚡ Analyze", use_container_width=True)
with col_btn2:
    clear_btn = st.button("🗑️ Clear", use_container_width=True)
with col_btn3:
    full_btn = st.button("🔬 Full Pipeline", use_container_width=True)

if clear_btn:
    st.rerun()

st.markdown("<hr>", unsafe_allow_html=True)

# ── render modules ────────────────────────────────────────────────────────────
def render_pos_tagging(text):
    st.markdown('<div class="section-title">🏷️ POS Tagging — Parts of Speech</div>', unsafe_allow_html=True)

    tagger = POSTagger()
    tokens = tagger.tokenize(text)
    tags   = tagger.pos_tag(tokens)

    tab1, tab2, tab3 = st.tabs(["Visual Tags", "Detailed Table", "Tag Legend"])

    with tab1:
        st.markdown('<div class="nlp-card">', unsafe_allow_html=True)
        html_tags = ""
        for word, tag in tags:
            # Map NLTK tags → CSS classes
            if tag.startswith("NN"): css = "NOUN"
            elif tag.startswith("VB"): css = "VERB"
            elif tag.startswith("JJ"): css = "ADJ"
            elif tag.startswith("RB"): css = "ADV"
            elif tag.startswith("NNP"): css = "PROPN"
            elif tag.startswith("CD"): css = "NUM"
            elif tag in (".", ",", ":", ";", "!", "?"): css = "PUNCT"
            elif tag in ("DT", "PDT", "WDT"): css = "DET"
            elif tag.startswith("PR") or tag.startswith("WP"): css = "PRON"
            elif tag in ("IN", "TO"): css = "ADP"
            elif tag in ("CC", "CS"): css = "CONJ"
            else: css = "OTHER"
            html_tags += f'<span class="token-badge badge-{css}">{word}<sup style="font-size:0.6em;opacity:0.7;margin-left:3px;">{tag}</sup></span>'
        st.markdown(html_tags, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # Tag frequency
        freq = Counter(t for _, t in tags)
        st.markdown('<div class="section-title" style="margin-top:1.2rem;">📊 Tag Frequency</div>', unsafe_allow_html=True)
        freq_df = pd.DataFrame(freq.most_common(), columns=["POS Tag", "Count"])
        st.bar_chart(freq_df.set_index("POS Tag"))

    with tab2:
        rows = []
        for i, (word, tag) in enumerate(tags):
            desc = tagger.TAG_DESCRIPTIONS.get(tag, "Other")
            rows.append({"#": i+1, "Token": word, "POS Tag": tag, "Description": desc})
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, hide_index=True)

    with tab3:
        legend = [
            ("NN/NNS", "Noun (singular/plural)", "NOUN"),
            ("NNP/NNPS", "Proper Noun (singular/plural)", "PROPN"),
            ("VB/VBD/VBG/VBN/VBP/VBZ", "Verb forms", "VERB"),
            ("JJ/JJR/JJS", "Adjective (base/comparative/superlative)", "ADJ"),
            ("RB/RBR/RBS", "Adverb forms", "ADV"),
            ("DT", "Determiner", "DET"),
            ("PRP/PRP$", "Personal/Possessive pronoun", "PRON"),
            ("IN", "Preposition or subordinating conjunction", "ADP"),
            ("CC", "Coordinating conjunction", "CONJ"),
            ("CD", "Cardinal number", "NUM"),
            ("., , :", "Punctuation", "PUNCT"),
        ]
        cols = st.columns(2)
        for i, (tag, desc, css) in enumerate(legend):
            with cols[i % 2]:
                st.markdown(
                    f'<span class="token-badge badge-{css}">{tag}</span> '
                    f'<span style="font-size:0.82rem;color:#94a3b8;">{desc}</span><br>',
                    unsafe_allow_html=True
                )


def render_syntactic_parsing(text):
    st.markdown('<div class="section-title">🌳 Syntactic Parsing</div>', unsafe_allow_html=True)

    parser = PCFGParser()
    tagger = POSTagger()
    tokens = tagger.tokenize(text)
    tags   = tagger.pos_tag(tokens)

    tab1, tab2, tab3, tab4 = st.tabs([
        "Constituency Tree", "Chunk Parsing", "Ambiguity Analysis", "Dynamic Programming (CKY)"
    ])

    with tab1:
        tree_str = parser.build_constituency_tree(tags)
        st.markdown('<div class="tree-container">' + tree_str + '</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="info-box">
        <b>Constituency Parsing</b> breaks a sentence into nested constituents (NP, VP, PP…)
        using Context-Free Grammar rules. The tree shows hierarchical phrase structure.
        </div>
        """, unsafe_allow_html=True)

    with tab2:
        chunks = parser.noun_phrase_chunk(tags)
        vp_chunks = parser.verb_phrase_chunk(tags)
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**🔵 Noun Phrases (NP)**")
            if chunks:
                for chunk in chunks:
                    st.markdown(f'<div class="hmm-state">📦 <b style="color:#7dd3fc;">{chunk}</b></div>', unsafe_allow_html=True)
            else:
                st.info("No NPs detected.")
        with col2:
            st.markdown("**🟣 Verb Phrases (VP)**")
            if vp_chunks:
                for chunk in vp_chunks:
                    st.markdown(f'<div class="hmm-state">⚡ <b style="color:#c4b5fd;">{chunk}</b></div>', unsafe_allow_html=True)
            else:
                st.info("No VPs detected.")

    with tab3:
        ambiguities = parser.detect_ambiguity(tags)
        st.markdown("**🔍 Ambiguity Report**")
        if ambiguities:
            for amb in ambiguities:
                st.markdown(f"""
                <div class="event-box">
                    <div style="color:#f472b6; font-weight:700; font-size:0.85rem;">⚠️ {amb['type']}</div>
                    <div style="color:#94a3b8; font-size:0.8rem; margin-top:4px;">{amb['description']}</div>
                    <div style="color:#e2e8f0; font-size:0.8rem; margin-top:4px;">
                        Token: <b style="color:#fcd34d;">{amb['token']}</b>
                    </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.success("✅ No significant ambiguities detected.")

        st.markdown("""
        <div class="info-box">
        <b>Parsing as Search:</b> Finding the correct parse tree from exponentially many possibilities
        is NP-hard in general. Dynamic programming (CKY) reduces this to O(n³|G|) time.
        </div>
        """, unsafe_allow_html=True)

    with tab4:
        cky_result = parser.cky_parse_demo(tokens[:8])  # limit for display
        st.markdown("**CKY Parse Table** (first 8 tokens)")
        st.markdown('<div class="nlp-card">', unsafe_allow_html=True)
        if cky_result:
            cky_df = pd.DataFrame(cky_result)
            st.dataframe(cky_df, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        st.markdown("""
        <div class="info-box">
        <b>CKY Algorithm:</b> Bottom-up dynamic programming parser for CNF grammars.
        Fills an n×n chart where cell [i,j] contains all non-terminals spanning positions i→j.
        Time complexity: O(n³ × |G|).
        </div>
        """, unsafe_allow_html=True)


def render_cfg_pcfg(text):
    st.markdown('<div class="section-title">📐 Context-Free & Probabilistic CFG</div>', unsafe_allow_html=True)

    parser = PCFGParser()
    tab1, tab2, tab3 = st.tabs(["CFG Rules", "PCFG Rules & Probabilities", "Splitting/Merging"])

    with tab1:
        st.markdown("**English CFG Grammar Rules:**")
        for rule in parser.CFG_RULES:
            st.markdown(f'<div class="pcfg-rule">{rule}</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="info-box" style="margin-top:1rem;">
        <b>Context-Free Grammars</b> are defined by a 4-tuple G=(N,Σ,R,S) where N=nonterminals,
        Σ=terminals, R=production rules, S=start symbol. A rule A→α means nonterminal A
        can be rewritten as string α.
        </div>
        """, unsafe_allow_html=True)

    with tab2:
        tagger = POSTagger()
        tokens = tagger.tokenize(text)
        tags   = tagger.pos_tag(tokens)
        pcfg   = parser.get_pcfg_rules(tags)
        st.markdown("**PCFG Rules derived from input:**")
        for rule, prob in sorted(pcfg.items(), key=lambda x: -x[1]):
            bar_w = int(prob * 100)
            st.markdown(f"""
            <div class="pcfg-rule">{rule} → <b style="color:#f472b6;">{prob:.3f}</b></div>
            <div class="prob-bar-outer">
                <div class="prob-bar-inner" style="width:{bar_w}%;"></div>
            </div>
            """, unsafe_allow_html=True)

    with tab3:
        st.markdown("**Latent Annotation: Splitting & Merging Nonterminals**")
        examples = [
            ("NP", "NP^S (subject)", "NP^O (object)", "NP^PP (prepositional)"),
            ("VP", "VP^trans (transitive)", "VP^intrans (intransitive)", "VP^aux (auxiliary)"),
            ("PP", "PP^loc (locative)", "PP^temp (temporal)", "PP^agent (agentive)"),
        ]
        for base, s1, s2, s3 in examples:
            st.markdown(f"""
            <div class="nlp-card" style="padding:0.8rem 1rem;">
              <span style="color:#f472b6;font-weight:800;font-family:'Space Mono',monospace;">{base}</span>
              <span style="color:#475569;margin:0 8px;">→</span>
              <span class="token-badge badge-NOUN">{s1}</span>
              <span class="token-badge badge-VERB">{s2}</span>
              <span class="token-badge badge-ADJ">{s3}</span>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("""
        <div class="info-box">
        <b>Splitting</b> adds subscripts to nonterminals to capture contextual distinctions
        (e.g. NP→NP-SBJ, NP-OBJ). <b>Merging</b> combines nonterminals that behave similarly
        to prevent over-splitting. Berkeley Parser uses EM to optimize these splits.
        </div>
        """, unsafe_allow_html=True)


def render_dependency(text):
    st.markdown('<div class="section-title">🔗 Dependency Grammar</div>', unsafe_allow_html=True)

    dep_parser = DependencyParser()
    deps = dep_parser.parse(text)

    tab1, tab2 = st.tabs(["Dependency Relations", "Dependency Table"])
    with tab1:
        if deps:
            for dep in deps:
                color = dep_parser.DEP_COLORS.get(dep['rel'], '#94a3b8')
                st.markdown(f"""
                <div class="hmm-state" style="display:flex; align-items:center; gap:12px;">
                    <span style="color:#7dd3fc; font-weight:700;">{dep['head']}</span>
                    <span style="color:{color}; font-size:0.7rem; background:#0f172a;
                           padding:2px 10px; border-radius:20px; border:1px solid {color};">
                        {dep['rel']}
                    </span>
                    <span style="color:#e2e8f0;">{dep['dependent']}</span>
                    <span style="color:#475569; font-size:0.68rem;">pos:{dep['dep_pos']}</span>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("Install spaCy for full dependency parsing: `pip install spacy && python -m spacy download en_core_web_sm`")

    with tab2:
        if deps:
            st.dataframe(pd.DataFrame(deps), use_container_width=True, hide_index=True)
        st.markdown("""
        <div class="info-box">
        <b>Dependency Grammars</b> represent syntactic structure as directed binary relations
        between words (head-dependent pairs) rather than phrase constituents.
        Relations include: nsubj, dobj, amod, prep, det, etc.
        </div>
        """, unsafe_allow_html=True)


def render_hmm(text):
    st.markdown('<div class="section-title">🎲 Hidden Markov Model & Viterbi</div>', unsafe_allow_html=True)

    tagger = POSTagger()
    tokens = tagger.tokenize(text)[:12]   # limit for clarity
    hmm    = HMMTagger()
    result = hmm.viterbi(tokens)

    tab1, tab2, tab3, tab4 = st.tabs([
        "Viterbi Decoding", "Forward Algorithm", "Emission/Transition", "HMM Theory"
    ])

    with tab1:
        st.markdown("**Viterbi Path (Most Likely Tag Sequence):**")
        for step in result['path']:
            st.markdown(f"""
            <div class="hmm-state">
                <span style="color:#475569; font-size:0.65rem; margin-right:8px;">t={step['t']}</span>
                <span style="color:#e2e8f0; font-weight:700;">{step['token']}</span>
                <span style="color:#818cf8; margin:0 8px;">→</span>
                <span style="color:#f472b6; font-weight:700;">{step['tag']}</span>
                <span style="color:#475569; font-size:0.7rem; margin-left:auto;">
                    log P = {step['log_prob']:.3f}
                </span>
            </div>
            """, unsafe_allow_html=True)
        st.markdown(f"""
        <div class="metric-pill">🎯 Total Log P = {result['total_log_prob']:.4f}</div>
        <div class="metric-pill">📏 Sequence Length = {len(tokens)}</div>
        """, unsafe_allow_html=True)

    with tab2:
        fwd = hmm.forward_algorithm(tokens)
        st.markdown("**Forward Probabilities α(t, state):**")
        if fwd:
            # ── FIX: avoid ValueError with mixed str/float columns ──────────
            fwd_df = pd.DataFrame(fwd).fillna(0.0)
            numeric_cols = fwd_df.select_dtypes(include="number").columns
            if len(numeric_cols):
                st.dataframe(
                    fwd_df.style.format("{:.4f}", subset=numeric_cols),
                    use_container_width=True,
                )
            else:
                st.dataframe(fwd_df.round(4), use_container_width=True)
            # ────────────────────────────────────────────────────────────────
        st.markdown("""
        <div class="info-box">
        <b>Forward Algorithm:</b> α(t,j) = P(o₁…oₜ, qₜ=j | λ)
        Computes the likelihood of the observation sequence using dynamic programming.
        Time complexity: O(T × N²)
        </div>
        """, unsafe_allow_html=True)

    with tab3:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Emission Probabilities P(word|tag)**")
            em_df = pd.DataFrame(hmm.emission_sample())
            st.dataframe(em_df, use_container_width=True, hide_index=True)
        with col2:
            st.markdown("**Transition Probabilities P(tagₜ|tagₜ₋₁)**")
            tr_df = pd.DataFrame(hmm.transition_sample())
            st.dataframe(tr_df, use_container_width=True, hide_index=True)

    with tab4:
        st.markdown("""
        <div class="nlp-card">
        <div class="section-title">HMM Formal Definition</div>
        <div style="font-family:'Space Mono',monospace; font-size:0.75rem; line-height:2; color:#94a3b8;">
        <b style="color:#38bdf8;">λ = (A, B, π)</b> where:<br>
        • <b style="color:#7dd3fc;">A</b> = Transition matrix  aᵢⱼ = P(qₜ=j | qₜ₋₁=i)<br>
        • <b style="color:#c4b5fd;">B</b> = Emission matrix   bⱼ(oₜ) = P(oₜ | qₜ=j)<br>
        • <b style="color:#6ee7b7;">π</b> = Initial state distribution<br><br>
        <b style="color:#f472b6;">Three Problems:</b><br>
        1. Likelihood: P(O|λ) — Forward Algorithm<br>
        2. Decoding:   argmax P(Q|O,λ) — Viterbi Algorithm<br>
        3. Learning:   argmax P(O|λ) — Forward-Backward (Baum-Welch)
        </div>
        </div>
        """, unsafe_allow_html=True)


def render_ner(text):
    st.markdown('<div class="section-title">🧩 Named Entity Recognition</div>', unsafe_allow_html=True)

    ie = InformationExtractor()
    entities = ie.extract_entities(text)

    tab1, tab2 = st.tabs(["Entity Highlights", "Entity Table"])

    with tab1:
        st.markdown('<div class="nlp-card">', unsafe_allow_html=True)
        if entities:
            html = ""
            entity_map = {e['text']: e['label'] for e in entities}
            remaining = text
            sorted_ents = sorted(entities, key=lambda x: text.find(x['text']))
            last_idx = 0
            for ent in sorted_ents:
                idx = text.find(ent['text'], last_idx)
                if idx == -1:
                    continue
                html += text[last_idx:idx]
                css = f"ner-{ent['label']}" if ent['label'] in [
                    "PERSON","ORG","GPE","DATE","MONEY","PERCENT","TIME","LOC","FAC","PRODUCT"
                ] else "ner-DEFAULT"
                html += f'<span class="ner-entity {css}">{ent["text"]}<sup style="font-size:0.6em;opacity:0.8;">{ent["label"]}</sup></span>'
                last_idx = idx + len(ent['text'])
            html += text[last_idx:]
            st.markdown(html, unsafe_allow_html=True)
        else:
            st.write(text)
        st.markdown("</div>", unsafe_allow_html=True)

        # Entity summary
        if entities:
            label_counts = Counter(e['label'] for e in entities)
            cols = st.columns(min(len(label_counts), 5))
            for i, (label, count) in enumerate(label_counts.most_common()):
                with cols[i % len(cols)]:
                    st.metric(label, count)

    with tab2:
        if entities:
            df = pd.DataFrame(entities)
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.info("No named entities found.")


def render_event_extraction(text):
    st.markdown('<div class="section-title">⚡ Event Extraction</div>', unsafe_allow_html=True)

    ie = InformationExtractor()
    events = ie.extract_events(text)

    if events:
        for ev in events:
            st.markdown(f"""
            <div class="event-box">
                <div style="display:flex; align-items:center; gap:10px; margin-bottom:8px;">
                    <span style="color:#f472b6; font-weight:800; font-size:0.9rem;">⚡ {ev['trigger']}</span>
                    <span style="background:#6d28d9; color:#e9d5ff; padding:2px 10px;
                           border-radius:20px; font-size:0.68rem; font-family:'Space Mono',monospace;">
                        {ev['event_type']}
                    </span>
                </div>
                <div style="display:flex; flex-wrap:wrap; gap:8px; font-size:0.78rem;">
                    {f'<span><b style="color:#94a3b8;">Agent:</b> <b style="color:#7dd3fc;">{ev["agent"]}</b></span>' if ev.get("agent") else ""}
                    {f'<span><b style="color:#94a3b8;">Patient:</b> <b style="color:#c4b5fd;">{ev["patient"]}</b></span>' if ev.get("patient") else ""}
                    {f'<span><b style="color:#94a3b8;">Location:</b> <b style="color:#6ee7b7;">{ev["location"]}</b></span>' if ev.get("location") else ""}
                    {f'<span><b style="color:#94a3b8;">Time:</b> <b style="color:#fcd34d;">{ev["time"]}</b></span>' if ev.get("time") else ""}
                </div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("No events detected.")

    st.markdown("""
    <div class="info-box">
    <b>Event Extraction</b> identifies mentions of events (actions, occurrences) and their
    arguments (Who did What to Whom, When, Where). Uses trigger words + argument role labeling.
    </div>
    """, unsafe_allow_html=True)


def render_relation_extraction(text):
    st.markdown('<div class="section-title">🔄 Relation Extraction</div>', unsafe_allow_html=True)

    re_extractor = RelationExtractor()
    relations = re_extractor.extract(text)

    if relations:
        for rel in relations:
            st.markdown(f"""
            <div class="nlp-card" style="padding:0.8rem 1.2rem;">
                <div style="display:flex; align-items:center; gap:12px; flex-wrap:wrap;">
                    <b style="color:#7dd3fc;">{rel['subject']}</b>
                    <span class="rel-chip">{rel['relation']}</span>
                    <b style="color:#c4b5fd;">{rel['object']}</b>
                    <span style="color:#475569; font-size:0.7rem; margin-left:auto;">
                        conf: {rel['confidence']:.2f}
                    </span>
                </div>
                <div style="color:#475569; font-size:0.72rem; margin-top:6px;
                            font-family:'Space Mono',monospace;">
                    Pattern: {rel['pattern']}
                </div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("No relations extracted.")

    st.markdown("""
    <div class="info-box">
    <b>Relation Extraction</b> detects semantic relationships between entities:
    LOCATED_IN, WORKS_FOR, FOUNDED_BY, HAS_AMOUNT, BORN_IN, etc.
    Uses rule-based patterns + dependency paths between entity pairs.
    </div>
    """, unsafe_allow_html=True)


def render_temporal(text):
    st.markdown('<div class="section-title">🕐 Temporal & Event Processing</div>', unsafe_allow_html=True)

    te = TemporalExtractor()
    temporals = te.extract(text)

    col1, col2 = st.columns(2)
    dates = [t for t in temporals if t['type'] in ('DATE', 'YEAR')]
    times = [t for t in temporals if t['type'] == 'TIME']
    durs  = [t for t in temporals if t['type'] == 'DURATION']
    rels  = [t for t in temporals if t['type'] == 'RELATIVE']

    with col1:
        st.markdown("**📅 Dates**")
        for d in dates:
            st.markdown(f'<div class="hmm-state">📅 <b style="color:#a5b4fc;">{d["text"]}</b> <span style="color:#475569;">[{d["normalized"]}]</span></div>', unsafe_allow_html=True)
        st.markdown("**⏱️ Durations**")
        for d in durs:
            st.markdown(f'<div class="hmm-state">⏱️ <b style="color:#6ee7b7;">{d["text"]}</b></div>', unsafe_allow_html=True)

    with col2:
        st.markdown("**🕐 Times**")
        for t in times:
            st.markdown(f'<div class="hmm-state">🕐 <b style="color:#fcd34d;">{t["text"]}</b></div>', unsafe_allow_html=True)
        st.markdown("**🔁 Relative Temporal**")
        for r in rels:
            st.markdown(f'<div class="hmm-state">🔁 <b style="color:#f472b6;">{r["text"]}</b></div>', unsafe_allow_html=True)

    if not temporals:
        st.info("No temporal expressions found.")

    st.markdown("""
    <div class="info-box">
    <b>Temporal Processing</b> uses TimeML annotations and TIMEX3 tags to normalize
    temporal expressions (e.g., "last Tuesday" → 2024-03-12, "3 years ago" → relative).
    </div>
    """, unsafe_allow_html=True)


def render_template_filling(text):
    st.markdown('<div class="section-title">📋 Template Filling</div>', unsafe_allow_html=True)

    ie = InformationExtractor()
    template = ie.fill_template(text)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**🗂️ Event Template**")
        st.markdown('<div class="nlp-card">', unsafe_allow_html=True)
        for slot, value in template['event'].items():
            st.markdown(f"""
            <div style="display:flex; justify-content:space-between; padding:6px 0;
                        border-bottom:1px solid #1e293b;">
                <span style="color:#64748b; font-family:'Space Mono',monospace;
                             font-size:0.75rem;">{slot}</span>
                <span style="color:#e2e8f0; font-weight:600; font-size:0.82rem;">
                    {value or '<span style="color:#374151;">—</span>'}
                </span>
            </div>
            """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown("**👤 Entity Template**")
        st.markdown('<div class="nlp-card">', unsafe_allow_html=True)
        for slot, value in template['entity'].items():
            st.markdown(f"""
            <div style="display:flex; justify-content:space-between; padding:6px 0;
                        border-bottom:1px solid #1e293b;">
                <span style="color:#64748b; font-family:'Space Mono',monospace;
                             font-size:0.75rem;">{slot}</span>
                <span style="color:#e2e8f0; font-weight:600; font-size:0.82rem;">
                    {value or '<span style="color:#374151;">—</span>'}
                </span>
            </div>
            """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
    <b>Template Filling</b> (also called Slot Filling) populates predefined scenario templates
    from text. Common in MUC (Message Understanding Conference) tasks: terrorist events,
    corporate mergers, disease outbreaks, etc.
    </div>
    """, unsafe_allow_html=True)


def render_qa(text):
    st.markdown('<div class="section-title">❓ Question Answering System</div>', unsafe_allow_html=True)

    qa = QASystem()

    st.markdown("**Ask questions about the text above:**")
    q = st.text_input("❓ Your Question", placeholder="Who visited London? / What amount was mentioned?")

    if q:
        answer = qa.answer(q, text)
        st.markdown(f"""
        <div class="event-box" style="margin-top:1rem;">
            <div style="color:#94a3b8; font-size:0.75rem; margin-bottom:4px;">Answer:</div>
            <div style="color:#e2e8f0; font-size:1.1rem; font-weight:700;">{answer['answer']}</div>
            <div style="color:#475569; font-size:0.72rem; margin-top:6px;">
                Confidence: {answer['confidence']:.2f} | Method: {answer['method']}
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("**💡 Suggested questions for this text:**")
    suggested = qa.suggest_questions(text)
    for sq in suggested:
        st.markdown(f'<span class="rel-chip">💬 {sq}</span>', unsafe_allow_html=True)


def render_coref(text):
    st.markdown('<div class="section-title">🔗 Coreference Resolution</div>', unsafe_allow_html=True)

    coref = CorefResolver()
    chains = coref.resolve(text)

    if chains:
        for i, chain in enumerate(chains):
            colors = ["#7dd3fc","#c4b5fd","#6ee7b7","#fcd34d","#f472b6","#fdba74"]
            c = colors[i % len(colors)]
            st.markdown(f"""
            <div class="nlp-card" style="border-left:3px solid {c};">
                <div style="color:{c}; font-weight:700; font-size:0.85rem; margin-bottom:8px;">
                    Chain {i+1}: {chain['entity']}
                </div>
                <div>
                    {"".join(f'<span class="token-badge badge-PROPN" style="border-color:{c};">{m}</span>' for m in chain['mentions'])}
                </div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("No coreference chains detected.")

    st.markdown("""
    <div class="info-box">
    <b>Coreference Resolution</b> identifies when different expressions refer to the same
    entity: "Tim Cook", "he", "the CEO", "Cook" → same person. Essential for IE pipelines.
    </div>
    """, unsafe_allow_html=True)


def render_sentiment(text):
    st.markdown('<div class="section-title">💬 Sentiment Analysis</div>', unsafe_allow_html=True)

    sa = SentimentAnalyzer()
    result = sa.analyze(text)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Overall Sentiment", result['label'])
    with col2:
        st.metric("Polarity Score", f"{result['score']:+.3f}")
    with col3:
        st.metric("Subjectivity", f"{result['subjectivity']:.3f}")

    st.markdown("**Sentence-level Sentiment:**")
    for sent in result['sentences']:
        color = "#6ee7b7" if sent['score'] > 0 else "#fca5a5" if sent['score'] < 0 else "#94a3b8"
        bar = int(abs(sent['score']) * 100)
        st.markdown(f"""
        <div class="hmm-state">
            <div style="color:#e2e8f0; font-size:0.8rem; margin-bottom:4px;">{sent['text'][:80]}{'…' if len(sent['text'])>80 else ''}</div>
            <div style="display:flex; align-items:center; gap:10px;">
                <div class="prob-bar-outer" style="flex:1;">
                    <div class="prob-bar-inner" style="width:{bar}%; background:{color};"></div>
                </div>
                <span style="color:{color}; font-family:'Space Mono',monospace; font-size:0.72rem;">
                    {sent['score']:+.3f}
                </span>
            </div>
        </div>
        """, unsafe_allow_html=True)


def render_summarization(text):
    st.markdown('<div class="section-title">📝 Text Summarization</div>', unsafe_allow_html=True)

    ts = TextSummarizer()

    col1, col2 = st.columns([1, 2])
    with col1:
        method = st.radio("Method", ["Extractive (TF-IDF)", "Lead-based", "Keyword-based"])
        ratio  = st.slider("Summary ratio", 0.1, 0.8, 0.3, 0.05)

    with col2:
        summary = ts.summarize(text, method=method, ratio=ratio)
        st.markdown(f"""
        <div class="nlp-card">
            <div class="section-title">📝 Summary</div>
            <div style="color:#e2e8f0; font-size:0.88rem; line-height:1.7;">{summary['text']}</div>
            <div style="margin-top:0.8rem;">
                <span class="metric-pill">📏 {summary['original_words']} → {summary['summary_words']} words</span>
                <span class="metric-pill">📉 {summary['compression']:.0%} compression</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("**🔑 Key Terms:**")
    for kw in summary.get('keywords', []):
        st.markdown(f'<span class="token-badge badge-NOUN">{kw}</span>', unsafe_allow_html=True)


def render_full_pipeline(text):
    st.markdown('<div class="section-title">📊 Full NLP Pipeline</div>', unsafe_allow_html=True)

    tagger   = POSTagger()
    ie       = InformationExtractor()
    te       = TemporalExtractor()
    re_ex    = RelationExtractor()
    sa       = SentimentAnalyzer()
    ts       = TextSummarizer()

    tokens   = tagger.tokenize(text)
    tags     = tagger.pos_tag(tokens)
    entities = ie.extract_entities(text)
    events   = ie.extract_events(text)
    relations = re_ex.extract(text)
    temporals = te.extract(text)
    sentiment = sa.analyze(text)
    summary   = ts.summarize(text)

    # Metrics row
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Tokens", len(tokens))
    c2.metric("Entities", len(entities))
    c3.metric("Events", len(events))
    c4.metric("Relations", len(relations))
    c5.metric("Sentiment", sentiment['label'])

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**🧩 Entities Found**")
        for e in entities[:10]:
            css = f"ner-{e['label']}" if e['label'] in ["PERSON","ORG","GPE","DATE","MONEY"] else "ner-DEFAULT"
            st.markdown(f'<span class="ner-entity {css}">{e["text"]} <sup>{e["label"]}</sup></span>', unsafe_allow_html=True)

        st.markdown("**🔄 Relations**")
        for r in relations[:5]:
            st.markdown(f"""
            <div class="hmm-state" style="font-size:0.78rem;">
                <b style="color:#7dd3fc;">{r['subject']}</b>
                <span class="rel-chip" style="margin:0 6px;">{r['relation']}</span>
                <b style="color:#c4b5fd;">{r['object']}</b>
            </div>
            """, unsafe_allow_html=True)

    with col2:
        st.markdown("**⚡ Events**")
        for ev in events[:5]:
            st.markdown(f"""
            <div class="event-box">
                <b style="color:#f472b6;">{ev['trigger']}</b>
                <span style="color:#818cf8; margin-left:8px; font-size:0.72rem;">{ev['event_type']}</span>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("**📝 Auto Summary**")
        st.markdown(f"""
        <div class="nlp-card">
            <div style="color:#e2e8f0; font-size:0.82rem; line-height:1.6;">{summary['text']}</div>
        </div>
        """, unsafe_allow_html=True)


def render_dashboard():
    st.markdown("""
    <div class="nlp-card">
        <div class="section-title">Welcome to MediExtract 🧠</div>
        <div style="color:#94a3b8; font-size:0.88rem; line-height:1.8;">
        MediExtract is a comprehensive Natural Language Processing suite covering every major
        NLP topic — from syntactic parsing and probabilistic grammars to information extraction,
        hidden Markov models, and question answering.
        </div>
    </div>
    """, unsafe_allow_html=True)

    modules_info = [
        ("🏷️ POS Tagging", "Penn Treebank tagset, token-level annotation, tag frequency analysis"),
        ("🌳 Syntactic Parsing", "Constituency trees, chunk parsing, ambiguity detection, CKY algorithm"),
        ("📐 CFG & PCFG", "Context-free rules, probabilistic grammars, nonterminal splitting/merging"),
        ("🔗 Dependency Grammar", "Head-dependent relations, typed dependencies, dependency tree visualization"),
        ("🎲 HMM / Viterbi", "Markov chains, forward algorithm, Viterbi decoding, Baum-Welch training"),
        ("🧩 NER", "Named entity recognition for PERSON, ORG, GPE, DATE, MONEY, and more"),
        ("⚡ Event Extraction", "Trigger detection, argument role labeling, event type classification"),
        ("🔄 Relation Extraction", "Subject-predicate-object triples, confidence scoring, pattern matching"),
        ("🕐 Temporal Processing", "TIMEX3 normalization, date/time/duration/relative expressions"),
        ("📋 Template Filling", "Slot filling for event and entity templates (MUC-style)"),
        ("❓ Question Answering", "Rule-based extractive QA with entity-aware answer selection"),
        ("🔗 Coreference", "Mention detection and coreference chain building"),
        ("💬 Sentiment Analysis", "Lexicon-based polarity scoring, sentence-level analysis"),
        ("📝 Summarization", "TF-IDF extractive, lead-based, and keyword-based summarization"),
    ]

    cols = st.columns(2)
    for i, (name, desc) in enumerate(modules_info):
        with cols[i % 2]:
            st.markdown(f"""
            <div class="nlp-card" style="padding:0.9rem 1.1rem; cursor:pointer;">
                <div style="font-weight:700; font-size:0.92rem; color:#e2e8f0;">{name}</div>
                <div style="color:#64748b; font-size:0.76rem; margin-top:3px;">{desc}</div>
            </div>
            """, unsafe_allow_html=True)


# ── dispatch ─────────────────────────────────────────────────────────────────
if analyze_btn or full_btn:
    if not input_text.strip():
        st.warning("⚠️ Please enter some text to analyze.")
    else:
        with st.spinner("🧠 Processing..."):
            if module == "🏠 Dashboard" or full_btn:
                render_full_pipeline(input_text)
            elif module == "🏷️ POS Tagging":
                render_pos_tagging(input_text)
            elif module == "🌳 Syntactic Parsing":
                render_syntactic_parsing(input_text)
            elif module == "📐 CFG & PCFG":
                render_cfg_pcfg(input_text)
            elif module == "🔗 Dependency Grammar":
                render_dependency(input_text)
            elif module == "🎲 HMM / Viterbi":
                render_hmm(input_text)
            elif module == "🧩 Named Entity Recognition":
                render_ner(input_text)
            elif module == "⚡ Event Extraction":
                render_event_extraction(input_text)
            elif module == "🔄 Relation Extraction":
                render_relation_extraction(input_text)
            elif module == "🕐 Temporal Processing":
                render_temporal(input_text)
            elif module == "📋 Template Filling":
                render_template_filling(input_text)
            elif module == "❓ Question Answering":
                render_qa(input_text)
            elif module == "🔗 Coreference Resolution":
                render_coref(input_text)
            elif module == "💬 Sentiment Analysis":
                render_sentiment(input_text)
            elif module == "📝 Text Summarization":
                render_summarization(input_text)
            elif module == "📊 Full Pipeline":
                render_full_pipeline(input_text)
else:
    if module == "🏠 Dashboard":
        render_dashboard()
    elif module == "❓ Question Answering":
        render_qa(input_text)
    else:
        st.markdown("""
        <div style="text-align:center; padding:3rem; color:#374151;">
            <div style="font-size:3rem;">⚡</div>
            <div style="font-family:'Syne',sans-serif; font-weight:700; font-size:1.1rem;
                        color:#475569; margin-top:1rem;">
                Enter text and click Analyze
            </div>
            <div style="color:#374151; font-size:0.82rem; margin-top:0.5rem;">
                Select a module from the sidebar to explore different NLP capabilities
            </div>
        </div>
        """, unsafe_allow_html=True)

# ── footer ───────────────────────────────────────────────────────────────────
st.markdown("<hr>", unsafe_allow_html=True)
st.markdown("""
<div style="text-align:center; font-family:'Space Mono',monospace; font-size:0.68rem;
            color:#374151; padding:0.5rem 0 1rem;">
    🧠 MediExtract · Advanced NLP Suite · Built with Python + Streamlit
    · Covering: POS · CFG · PCFG · HMM · NER · IE · QA
</div>
""", unsafe_allow_html=True)