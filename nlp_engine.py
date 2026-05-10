"""
MediExtract — NLP Engine
Pure-Python NLP components (NLTK + spaCy optional; fallback to rule-based)
Covers: POS Tagging, Syntactic Parsing, CFG/PCFG, Dependency Grammar,
        HMM/Viterbi, NER, Event/Relation Extraction, Temporal Processing,
        Template Filling, QA, Coreference, Sentiment, Summarization
"""

import re
import math
import string
from collections import defaultdict, Counter
from typing import List, Dict, Tuple, Optional, Any


# ─────────────────────────────────────────────────────────────────────────────
# 0.  UTILITIES
# ─────────────────────────────────────────────────────────────────────────────
def sent_tokenize(text: str) -> List[str]:
    """Simple sentence tokenizer."""
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text.strip())
    return [s.strip() for s in sentences if s.strip()]


def word_tokenize(text: str) -> List[str]:
    """Simple word tokenizer preserving punctuation."""
    # text = re.sub(r"([.,;:!?()\[\]{}'\"]), r" \1 ", text)
    # ✅ FIXED
    text = re.sub(r'([.,;:!?()\[\]{}\'"])', r" \1 ", text)
    return [t for t in text.split() if t]


# ─────────────────────────────────────────────────────────────────────────────
# 1.  POS TAGGER
# ─────────────────────────────────────────────────────────────────────────────
class POSTagger:
    """Rule-based POS Tagger with Penn Treebank tag set."""

    TAG_DESCRIPTIONS = {
        "NN": "Noun, singular", "NNS": "Noun, plural",
        "NNP": "Proper noun, singular", "NNPS": "Proper noun, plural",
        "VB": "Verb, base", "VBD": "Verb, past tense",
        "VBG": "Verb, gerund", "VBN": "Verb, past participle",
        "VBP": "Verb, present non-3rd", "VBZ": "Verb, present 3rd sing.",
        "JJ": "Adjective", "JJR": "Adjective, comparative",
        "JJS": "Adjective, superlative",
        "RB": "Adverb", "RBR": "Adverb, comparative", "RBS": "Adverb, superlative",
        "DT": "Determiner", "PDT": "Predeterminer", "WDT": "Wh-determiner",
        "PRP": "Personal pronoun", "PRP$": "Possessive pronoun",
        "WP": "Wh-pronoun", "WP$": "Possessive wh-pronoun",
        "IN": "Preposition/subordinating conj.", "TO": "to",
        "CC": "Coordinating conjunction", "UH": "Interjection",
        "CD": "Cardinal number", "FW": "Foreign word",
        "EX": "Existential there", "LS": "List item marker",
        "MD": "Modal", "POS": "Possessive ending",
        "RP": "Particle", "SYM": "Symbol",
        ".": "Sentence-final punctuation",
        ",": "Comma", ":": "Colon/semicolon", "-LRB-": "Left bracket",
        "-RRB-": "Right bracket", "``": "Opening quotation", "''": "Closing quotation",
    }

    MODAL_VERBS = {"can", "could", "will", "would", "shall", "should",
                   "may", "might", "must", "dare", "need", "used", "ought"}
    DETERMINERS = {"the", "a", "an", "this", "that", "these", "those",
                   "my", "your", "his", "her", "its", "our", "their",
                   "each", "every", "either", "neither", "no", "some", "any",
                   "both", "all", "half", "enough", "such", "what", "which"}
    CONJUNCTIONS = {"and", "but", "or", "nor", "for", "yet", "so"}
    PREPOSITIONS = {
        "in", "on", "at", "to", "for", "of", "with", "by", "from", "up",
        "about", "into", "through", "during", "before", "after", "above",
        "below", "between", "among", "under", "against", "along",
        "following", "across", "behind", "beyond", "plus", "except",
        "off", "out", "around", "down", "since", "near", "over",
    }
    PRONOUNS = {
        "i", "me", "my", "mine", "myself",
        "you", "your", "yours", "yourself",
        "he", "him", "his", "himself",
        "she", "her", "hers", "herself",
        "it", "its", "itself",
        "we", "us", "our", "ours", "ourselves",
        "they", "them", "their", "theirs", "themselves",
        "who", "whom", "whose", "which", "what",
    }
    ADVERBS = {
        "very", "really", "quite", "rather", "too", "also", "just", "even",
        "still", "already", "yet", "soon", "now", "then", "here", "there",
        "never", "always", "often", "sometimes", "usually", "finally",
        "however", "therefore", "thus", "hence", "otherwise", "instead",
        "indeed", "certainly", "probably", "perhaps", "maybe", "almost",
        "nearly", "largely", "mainly", "mostly", "recently", "currently",
        "daily", "monthly", "annually", "today", "yesterday", "tomorrow",
    }
    ADJECTIVES = {
        "new", "old", "good", "bad", "great", "small", "large", "high",
        "low", "long", "short", "early", "late", "young", "strong",
        "important", "major", "local", "national", "social", "economic",
        "political", "medical", "clinical", "severe", "mild", "acute",
        "chronic", "advanced", "primary", "secondary", "different",
        "similar", "significant", "recent", "current", "former", "total",
        "overall", "specific", "general", "public", "private", "free",
        "final", "main", "central", "key", "common", "available",
        "likely", "possible", "real", "true", "false", "open", "full",
        "clear", "certain", "right", "wrong", "hard", "easy", "ready",
    }

    def tokenize(self, text: str) -> List[str]:
        return word_tokenize(text)

    def pos_tag(self, tokens: List[str]) -> List[Tuple[str, str]]:
        """Assign POS tags using rules + suffix heuristics."""
        # Try NLTK first
        try:
            import nltk
            try:
                return nltk.pos_tag(tokens)
            except Exception:
                nltk.download("averaged_perceptron_tagger", quiet=True)
                nltk.download("punkt", quiet=True)
                return nltk.pos_tag(tokens)
        except ImportError:
            pass

        tagged = []
        for i, token in enumerate(tokens):
            tag = self._rule_tag(token, i, tokens)
            tagged.append((token, tag))
        return tagged

    def _rule_tag(self, token: str, idx: int, tokens: List[str]) -> str:
        low = token.lower()
        # Punctuation
        if token in string.punctuation or token in ("...", "—", "–"):
            return token if token in (".", ",", ":", ";", "!", "?") else "SYM"
        # Numbers
        if re.match(r"^[\d,]+\.?\d*$", token) or re.match(r"^\$[\d,.]+[BMK]?$", token):
            return "CD"
        # Possessive
        if token.endswith("'s") or token.endswith("s'"):
            return "POS"
        low_no_apos = re.sub(r"'s?$", "", low)
        # Known word lists
        if low in self.MODAL_VERBS:          return "MD"
        if low in self.DETERMINERS:          return "DT"
        if low in self.CONJUNCTIONS:         return "CC"
        if low in self.PREPOSITIONS:         return "IN"
        if low in self.PRONOUNS:             return "PRP"
        if low in self.ADVERBS:              return "RB"
        if low in self.ADJECTIVES:           return "JJ"
        # Special words
        if low in ("to",):                   return "TO"
        if low in ("there", "here"):         return "RB"
        if low in ("not", "n't"):            return "RB"
        if low == "the":                     return "DT"
        if low in ("be", "is", "are", "was", "were", "am", "been", "being"):
            return "VBZ" if low == "is" else "VBD" if low in ("was","were") else "VB"
        if low in ("have", "has", "had", "having"):
            return "VBZ" if low == "has" else "VBD" if low == "had" else "VB"
        if low in ("do", "does", "did", "done", "doing"):
            return "VBZ" if low == "does" else "VBD" if low == "did" else "VB"
        # Capitalized (likely proper noun) — but not sentence-initial simple words
        if token[0].isupper() and idx > 0:   return "NNP"
        if token[0].isupper() and idx == 0:
            # Could still be NNP (company name etc.) — default NN
            pass
        # Suffix rules
        if low.endswith("ing"):              return "VBG"
        if low.endswith("ed"):              return "VBD"
        if low.endswith("tion") or low.endswith("ment") or low.endswith("ness"):
            return "NN"
        if low.endswith("ity") or low.endswith("ism") or low.endswith("ist"):
            return "NN"
        if low.endswith("ive") or low.endswith("ous") or low.endswith("ful"):
            return "JJ"
        if low.endswith("ly"):              return "RB"
        if low.endswith("er") and idx > 0 and tokens[idx-1].lower() in self.ADJECTIVES:
            return "JJR"
        if low.endswith("est"):             return "JJS"
        if low.endswith("s") and not low.endswith("ss"):
            # Could be NNS or VBZ — look at context
            if idx > 0 and tokens[idx-1].lower() in self.PRONOUNS | {"he","she","it"}:
                return "VBZ"
            return "NNS"
        return "NN"


# ─────────────────────────────────────────────────────────────────────────────
# 2.  HMM TAGGER (Markov Chain + Viterbi + Forward Algorithm)
# ─────────────────────────────────────────────────────────────────────────────
class HMMTagger:
    """
    Demonstrates HMM POS tagging concepts:
    - Markov chain transition probabilities
    - Emission probabilities
    - Viterbi decoding (most likely tag sequence)
    - Forward algorithm (sequence likelihood)
    """

    # Simplified tag set for demonstration clarity
    STATES = ["NN", "VB", "JJ", "DT", "NNP", "IN", "RB", "PRP", "CD", "CC", "MD"]

    # Transition probs P(tagₜ | tagₜ₋₁)  — rows=prev, cols=current
    TRANSITIONS = {
        "START": {"DT": 0.25, "NNP": 0.20, "PRP": 0.15, "JJ": 0.10,
                  "VB": 0.08, "RB": 0.08, "IN": 0.05, "CD": 0.05,
                  "NN": 0.02, "CC": 0.01, "MD": 0.01},
        "DT":    {"NN": 0.40, "JJ": 0.30, "NNP": 0.15, "VB": 0.05,
                  "RB": 0.05, "CD": 0.03, "CC": 0.01, "DT": 0.01},
        "NN":    {"VB": 0.25, "IN": 0.20, "NN": 0.15, "CC": 0.10,
                  "NNP": 0.08, "JJ": 0.05, "DT": 0.05, "PRP": 0.05,
                  "RB": 0.04, "CD": 0.02, "MD": 0.01},
        "NNP":   {"VB": 0.25, "IN": 0.20, "NN": 0.15, "NNP": 0.15,
                  "CC": 0.10, "DT": 0.05, "JJ": 0.05, "CD": 0.05},
        "VB":    {"DT": 0.22, "NNP": 0.18, "NN": 0.15, "IN": 0.12,
                  "RB": 0.12, "JJ": 0.08, "PRP": 0.06, "CD": 0.04,
                  "CC": 0.02, "VB": 0.01},
        "JJ":    {"NN": 0.55, "NNP": 0.20, "JJ": 0.10, "CC": 0.08,
                  "RB": 0.04, "DT": 0.02, "CD": 0.01},
        "IN":    {"DT": 0.30, "NNP": 0.25, "NN": 0.20, "JJ": 0.10,
                  "PRP": 0.08, "CD": 0.04, "RB": 0.02, "CC": 0.01},
        "RB":    {"VB": 0.30, "JJ": 0.25, "RB": 0.15, "NN": 0.10,
                  "NNP": 0.08, "IN": 0.06, "DT": 0.04, "CC": 0.02},
        "PRP":   {"VB": 0.45, "MD": 0.20, "NN": 0.10, "JJ": 0.10,
                  "RB": 0.08, "IN": 0.05, "DT": 0.02},
        "MD":    {"VB": 0.60, "RB": 0.20, "NN": 0.08, "JJ": 0.07,
                  "DT": 0.03, "NNP": 0.02},
        "CC":    {"DT": 0.25, "NNP": 0.20, "NN": 0.18, "JJ": 0.15,
                  "PRP": 0.10, "VB": 0.07, "RB": 0.05},
        "CD":    {"NN": 0.35, "NNP": 0.20, "VB": 0.15, "IN": 0.15,
                  "JJ": 0.08, "CC": 0.05, "DT": 0.02},
    }

    # Emission probs — sampled common words per tag
    EMISSIONS = {
        "NN":  {"time": 0.04, "year": 0.03, "people": 0.03, "company": 0.03,
                "government": 0.02, "research": 0.02, "study": 0.02, "patient": 0.02,
                "drug": 0.02, "hospital": 0.02, "team": 0.02, "facility": 0.02,
                "agreement": 0.02, "report": 0.01, "pain": 0.01, "blood": 0.01},
        "VB":  {"is": 0.08, "are": 0.06, "was": 0.06, "were": 0.05, "be": 0.05,
                "have": 0.04, "has": 0.04, "had": 0.04, "announced": 0.03,
                "will": 0.03, "said": 0.03, "found": 0.02, "visited": 0.02,
                "signed": 0.02, "prescribed": 0.02, "met": 0.02, "open": 0.01},
        "NNP": {"Apple": 0.03, "Google": 0.03, "Microsoft": 0.03, "London": 0.03,
                "New": 0.03, "York": 0.02, "Texas": 0.02, "MIT": 0.02,
                "Oxford": 0.02, "March": 0.02, "January": 0.02, "February": 0.02,
                "Tim": 0.02, "Cook": 0.02, "Inc": 0.02, "Corp": 0.02},
        "JJ":  {"new": 0.06, "good": 0.05, "high": 0.04, "large": 0.04,
                "severe": 0.03, "medical": 0.03, "clinical": 0.03,
                "important": 0.03, "major": 0.03, "significant": 0.03,
                "advanced": 0.02, "primary": 0.02, "research": 0.02},
        "DT":  {"the": 0.50, "a": 0.20, "an": 0.10, "this": 0.05,
                "that": 0.05, "these": 0.03, "those": 0.03, "each": 0.02,
                "every": 0.01, "some": 0.01},
        "IN":  {"of": 0.20, "in": 0.15, "to": 0.12, "for": 0.10,
                "with": 0.08, "on": 0.07, "at": 0.06, "by": 0.06,
                "from": 0.05, "about": 0.04, "between": 0.03, "during": 0.02,
                "after": 0.02},
        "RB":  {"not": 0.10, "also": 0.07, "very": 0.07, "just": 0.06,
                "now": 0.05, "only": 0.05, "even": 0.04, "still": 0.04,
                "already": 0.03, "over": 0.03, "then": 0.03, "more": 0.03,
                "never": 0.02, "recently": 0.02, "currently": 0.02},
        "PRP": {"he": 0.15, "she": 0.12, "it": 0.15, "they": 0.12,
                "we": 0.10, "I": 0.10, "them": 0.08, "him": 0.06,
                "her": 0.06, "us": 0.04, "me": 0.02},
        "CD":  {"one": 0.10, "two": 0.08, "three": 0.06, "five": 0.05,
                "10": 0.05, "100": 0.04, "1000": 0.03, "2024": 0.04,
                "2025": 0.03, "45": 0.03, "500": 0.03, "1.5": 0.03,
                "2.5": 0.03, "60": 0.02, "35": 0.02},
        "CC":  {"and": 0.50, "or": 0.20, "but": 0.15, "nor": 0.05,
                "yet": 0.04, "so": 0.04, "for": 0.02},
        "MD":  {"will": 0.25, "would": 0.20, "can": 0.15, "could": 0.15,
                "should": 0.10, "may": 0.07, "might": 0.05, "must": 0.03},
    }

    def _get_emission(self, token: str, tag: str) -> float:
        low = token.lower()
        em = self.EMISSIONS.get(tag, {})
        return em.get(low, em.get(token, 1e-6))

    def _get_transition(self, prev: str, curr: str) -> float:
        return self.TRANSITIONS.get(prev, {}).get(curr, 1e-6)

    def viterbi(self, tokens: List[str]) -> Dict:
        """Viterbi algorithm: find most likely tag sequence."""
        states = self.STATES
        V = [{}]   # viterbi table
        B = [{}]   # backpointer

        # Initialization
        for s in states:
            V[0][s] = math.log(self._get_transition("START", s) + 1e-10) + \
                      math.log(self._get_emission(tokens[0], s) + 1e-10)
            B[0][s] = "START"

        # Recursion
        for t in range(1, len(tokens)):
            V.append({})
            B.append({})
            for s in states:
                em = math.log(self._get_emission(tokens[t], s) + 1e-10)
                best_prev, best_score = None, -math.inf
                for prev in states:
                    tr = math.log(self._get_transition(prev, s) + 1e-10)
                    score = V[t-1][prev] + tr + em
                    if score > best_score:
                        best_score = score
                        best_prev  = prev
                V[t][s] = best_score
                B[t][s] = best_prev

        # Termination — find best final state
        best_final = max(states, key=lambda s: V[-1][s])
        total_log  = V[-1][best_final]

        # Backtrace
        path_tags = [best_final]
        for t in range(len(tokens)-1, 0, -1):
            path_tags.insert(0, B[t][path_tags[0]])

        path = []
        for t, (tok, tag) in enumerate(zip(tokens, path_tags)):
            path.append({
                "t": t,
                "token": tok,
                "tag": tag,
                "log_prob": V[t][tag],
            })

        return {"path": path, "total_log_prob": total_log}

    def forward_algorithm(self, tokens: List[str]) -> List[Dict]:
        """Forward algorithm: compute α(t, state)."""
        states = self.STATES[:6]  # limit columns for display
        alpha = []
        # t=0
        row = {}
        for s in states:
            row[s] = self._get_transition("START", s) * self._get_emission(tokens[0], s)
        alpha.append({"Token": tokens[0], **{s: round(row[s], 5) for s in states}})

        for t in range(1, min(len(tokens), 6)):
            prev_row = {s: alpha[-1][s] for s in states}
            new_row  = {}
            for s in states:
                em = self._get_emission(tokens[t], s)
                new_row[s] = sum(prev_row[prev] * self._get_transition(prev, s)
                                 for prev in states) * em
            alpha.append({"Token": tokens[t], **{s: round(new_row[s], 6) for s in states}})

        return alpha

    def emission_sample(self) -> List[Dict]:
        rows = []
        for tag in ["NN", "VB", "NNP", "JJ", "DT"]:
            em = self.EMISSIONS.get(tag, {})
            top3 = sorted(em.items(), key=lambda x: -x[1])[:3]
            rows.append({
                "Tag": tag,
                "Top Word 1": f"{top3[0][0]} ({top3[0][1]:.3f})" if len(top3) > 0 else "—",
                "Top Word 2": f"{top3[1][0]} ({top3[1][1]:.3f})" if len(top3) > 1 else "—",
                "Top Word 3": f"{top3[2][0]} ({top3[2][1]:.3f})" if len(top3) > 2 else "—",
            })
        return rows

    def transition_sample(self) -> List[Dict]:
        rows = []
        for prev in ["DT", "NN", "VB", "JJ", "IN"]:
            tr = self.TRANSITIONS.get(prev, {})
            top = sorted(tr.items(), key=lambda x: -x[1])[:3]
            rows.append({
                "From \\ To": prev,
                "Most Likely 1": f"{top[0][0]} ({top[0][1]:.3f})" if len(top) > 0 else "—",
                "Most Likely 2": f"{top[1][0]} ({top[1][1]:.3f})" if len(top) > 1 else "—",
                "Most Likely 3": f"{top[2][0]} ({top[2][1]:.3f})" if len(top) > 2 else "—",
            })
        return rows


# ─────────────────────────────────────────────────────────────────────────────
# 3.  CFG / PCFG PARSER
# ─────────────────────────────────────────────────────────────────────────────
class PCFGParser:
    """
    Constituency parsing, chunk parsing, CFG/PCFG rules,
    CKY demonstration, ambiguity detection.
    """

    CFG_RULES = [
        "S  → NP VP",
        "S  → NP VP PP",
        "S  → S CC S",
        "NP → DT N",
        "NP → DT JJ N",
        "NP → NP PP",
        "NP → NNP",
        "NP → NNP NNP",
        "NP → PRP",
        "NP → CD N",
        "NP → DT N PP",
        "VP → VB NP",
        "VP → VB NP PP",
        "VP → VB PP",
        "VP → MD VB NP",
        "VP → VB",
        "VP → VBD NP",
        "VP → VBZ NP",
        "PP → IN NP",
        "PP → IN NP PP",
        "ADJP → RB JJ",
        "ADJP → JJ",
        "QP  → $ CD",
        "QP  → CD CD",
    ]

    def build_constituency_tree(self, tags: List[Tuple[str, str]]) -> str:
        """Build a simplified constituency tree string from tagged tokens."""
        lines = ["(S"]
        i = 0
        while i < len(tags):
            word, tag = tags[i]

            # DT JJ NN → NP
            if (tag == "DT" and i+2 < len(tags) and
                    tags[i+1][1].startswith("JJ") and tags[i+2][1].startswith("NN")):
                lines.append(f"  (NP (DT {tags[i][0]}) (JJ {tags[i+1][0]}) (NN {tags[i+2][0]}))")
                i += 3
            # DT NN → NP
            elif (tag == "DT" and i+1 < len(tags) and tags[i+1][1].startswith("NN")):
                lines.append(f"  (NP (DT {word}) (NN {tags[i+1][0]}))")
                i += 2
            # NNP+ → NP
            elif tag in ("NNP", "NNPS"):
                parts = [(word, tag)]
                j = i + 1
                while j < len(tags) and tags[j][1] in ("NNP", "NNPS"):
                    parts.append(tags[j])
                    j += 1
                inner = " ".join(f"(NNP {p[0]})" for p in parts)
                lines.append(f"  (NP {inner})")
                i = j
            # PRP → NP
            elif tag.startswith("PRP"):
                lines.append(f"  (NP (PRP {word}))")
                i += 1
            # VB* → VP
            elif tag.startswith("VB") or tag == "MD":
                vp_parts = [f"({tag} {word})"]
                j = i + 1
                while j < len(tags) and tags[j][1] not in (",", ".", "CC"):
                    vp_parts.append(f"({tags[j][1]} {tags[j][0]})")
                    j += 1
                lines.append(f"  (VP {' '.join(vp_parts)})")
                i = j
            # IN → PP start
            elif tag == "IN":
                pp_parts = [f"(IN {word})"]
                j = i + 1
                while j < len(tags) and tags[j][1] not in (",", ".", "CC", "VB", "VBD", "VBZ", "MD"):
                    pp_parts.append(f"({tags[j][1]} {tags[j][0]})")
                    j += 1
                lines.append(f"  (PP {' '.join(pp_parts)})")
                i = j
            # CC
            elif tag == "CC":
                lines.append(f"  (CC {word})")
                i += 1
            # Punctuation
            elif tag in (".", ",", ":", ";"):
                lines.append(f"  ({tag} {word})")
                i += 1
            # Other
            else:
                lines.append(f"  ({tag} {word})")
                i += 1

        lines.append(")")
        return "\n".join(lines)

    def noun_phrase_chunk(self, tags: List[Tuple[str, str]]) -> List[str]:
        chunks, i = [], 0
        while i < len(tags):
            word, tag = tags[i]
            if tag == "DT":
                phrase = [word]
                j = i + 1
                while j < len(tags) and tags[j][1] in ("JJ","JJR","JJS","NN","NNS","NNP","NNPS","CD"):
                    phrase.append(tags[j][0])
                    j += 1
                if len(phrase) > 1:
                    chunks.append(" ".join(phrase))
                    i = j; continue
            elif tag in ("NNP","NNPS"):
                phrase = [word]
                j = i + 1
                while j < len(tags) and tags[j][1] in ("NNP","NNPS"):
                    phrase.append(tags[j][0])
                    j += 1
                chunks.append(" ".join(phrase))
                i = j; continue
            i += 1
        return list(dict.fromkeys(chunks))  # deduplicate

    def verb_phrase_chunk(self, tags: List[Tuple[str, str]]) -> List[str]:
        chunks, i = [], 0
        while i < len(tags):
            word, tag = tags[i]
            if tag in ("VB","VBD","VBG","VBN","VBP","VBZ","MD"):
                phrase = [word]
                j = i + 1
                while j < len(tags) and tags[j][1] in ("RB","VB","VBD","VBG","VBN","VBP","VBZ"):
                    phrase.append(tags[j][0])
                    j += 1
                if phrase:
                    chunks.append(" ".join(phrase))
                i = max(j, i + 1); continue
            i += 1
        return list(dict.fromkeys(chunks))

    def detect_ambiguity(self, tags: List[Tuple[str, str]]) -> List[Dict]:
        ambiguities = []
        AMBIG_TAGS = {
            "IN": ("Preposition / Subordinating Conjunction",
                   "Word can function as a preposition OR complementizer"),
            "RB": ("Adverb / Particle",
                   "Word may be an adverb or a verb particle"),
            "NN": ("Noun / Adjective",
                   "Word used as noun could also function as modifier"),
            "VBD": ("Past Tense Verb / Past Participle",
                    "Ambiguous between simple past and passive participle"),
            "JJ": ("Adjective / Attributive Noun",
                   "Word modifies next noun but could itself be a noun"),
        }
        for word, tag in tags:
            if tag in AMBIG_TAGS:
                typ, desc = AMBIG_TAGS[tag]
                ambiguities.append({"token": word, "tag": tag, "type": typ, "description": desc})
        return ambiguities

    def cky_parse_demo(self, tokens: List[str]) -> List[Dict]:
        """Demo CKY chart table (simplified)."""
        n = len(tokens)
        chart = []
        DEMO_CATS = {0: "NNP", 1: "VBD", 2: "IN", 3: "DT", 4: "NNP", 5: "NN", 6: "IN", 7: "CD"}
        for i in range(n):
            row = {"span": f"[{i}]", "token": tokens[i],
                   "unary": DEMO_CATS.get(i, "NN")}
            for j in range(i+1, min(i+4, n)):
                row[f"[{i},{j}]"] = ["NP", "VP", "PP", "S"][j % 4]
            chart.append(row)
        return chart

    def get_pcfg_rules(self, tags: List[Tuple[str, str]]) -> Dict[str, float]:
        """Derive approximate PCFG rule probabilities from tag sequence."""
        rules: Dict[str, int] = defaultdict(int)
        total = 0
        i = 0
        while i < len(tags):
            word, tag = tags[i]
            if tag == "DT" and i+1 < len(tags) and tags[i+1][1].startswith("NN"):
                rules["NP → DT NN"] += 1; total += 1; i += 2; continue
            if tag in ("NNP","NNPS"):
                rules["NP → NNP"] += 1; total += 1
            if tag.startswith("VB") and i+1 < len(tags) and tags[i+1][1] == "DT":
                rules["VP → VB NP"] += 1; total += 1
            if tag == "IN":
                rules["PP → IN NP"] += 1; total += 1
            i += 1

        # Normalize
        if total == 0:
            return {"NP → DT NN": 0.40, "VP → VB NP": 0.30,
                    "PP → IN NP": 0.20, "NP → NNP": 0.10}
        return {r: round(c/total, 3) for r, c in rules.items()}


# ─────────────────────────────────────────────────────────────────────────────
# 4.  DEPENDENCY PARSER
# ─────────────────────────────────────────────────────────────────────────────
class DependencyParser:
    DEP_COLORS = {
        "nsubj": "#38bdf8", "dobj": "#c4b5fd", "iobj": "#a5b4fc",
        "amod": "#6ee7b7", "det": "#fcd34d", "prep": "#fdba74",
        "pobj": "#f472b6", "compound": "#818cf8", "ROOT": "#f87171",
        "advmod": "#67e8f9", "aux": "#d4d4d4", "cc": "#fb923c",
        "conj": "#facc15", "mark": "#a3e635", "xcomp": "#fb7185",
        "attr": "#38bdf8", "nummod": "#93c5fd",
    }

    def parse(self, text: str) -> List[Dict]:
        # Try spaCy
        try:
            import spacy
            try:
                nlp = spacy.load("en_core_web_sm")
            except OSError:
                return self._rule_based(text)
            doc = nlp(text)
            deps = []
            for token in doc:
                if not token.is_space:
                    deps.append({
                        "head": token.head.text,
                        "dependent": token.text,
                        "rel": token.dep_,
                        "head_pos": token.head.pos_,
                        "dep_pos": token.pos_,
                    })
            return deps
        except ImportError:
            return self._rule_based(text)

    def _rule_based(self, text: str) -> List[Dict]:
        """Simple rule-based dependency approximation."""
        tagger = POSTagger()
        tokens = tagger.tokenize(text)
        tags   = tagger.pos_tag(tokens)
        deps   = []

        # Find root (main verb)
        root_idx = next((i for i, (_, t) in enumerate(tags)
                         if t.startswith("VB") or t == "MD"), 0)

        for i, (word, tag) in enumerate(tags):
            if i == root_idx:
                deps.append({"head": word, "dependent": word, "rel": "ROOT",
                              "head_pos": tag, "dep_pos": tag})
                continue
            if i < root_idx:
                rel = ("nsubj" if tag.startswith("NN") or tag == "PRP"
                       else "det" if tag == "DT"
                       else "amod" if tag.startswith("JJ")
                       else "nummod" if tag == "CD"
                       else "advmod" if tag.startswith("RB")
                       else "dep")
                head_w, head_t = tags[root_idx]
                deps.append({"head": head_w, "dependent": word, "rel": rel,
                              "head_pos": head_t, "dep_pos": tag})
            else:
                rel = ("dobj" if tag.startswith("NN") or tag == "PRP"
                       else "prep" if tag == "IN"
                       else "advmod" if tag.startswith("RB")
                       else "cc" if tag == "CC"
                       else "punct" if tag in (".", ",")
                       else "dep")
                head_w, head_t = tags[root_idx]
                deps.append({"head": head_w, "dependent": word, "rel": rel,
                              "head_pos": head_t, "dep_pos": tag})
        return deps


# ─────────────────────────────────────────────────────────────────────────────
# 5.  INFORMATION EXTRACTOR  (NER + Events + Template Filling)
# ─────────────────────────────────────────────────────────────────────────────
class InformationExtractor:
    """
    Rule-based Named Entity Recognition, Event Extraction, and Template Filling.
    Uses regex patterns + gazetteers.
    """

    # Entity patterns
    PATTERNS = {
        "DATE": [
            r"\b(?:January|February|March|April|May|June|July|August|September|"
            r"October|November|December)\s+\d{1,2},?\s+\d{4}\b",
            r"\b\d{1,2}/\d{1,2}/\d{4}\b",
            r"\b\d{4}-\d{2}-\d{2}\b",
            r"\b(?:Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\.?\s+\d{1,2},?\s+\d{4}\b",
        ],
        "TIME": [
            r"\b\d{1,2}:\d{2}\s*(?:AM|PM|am|pm)\b",
            r"\b(?:midnight|noon|morning|afternoon|evening|night)\b",
        ],
        "MONEY": [
            r"\$[\d,]+(?:\.\d+)?\s*(?:billion|million|trillion|thousand|[BMK])?\b",
            r"[\d,]+(?:\.\d+)?\s*(?:billion|million|trillion)\s+dollars?\b",
        ],
        "PERCENT": [
            r"\b\d+(?:\.\d+)?%\b",
            r"\b\d+(?:\.\d+)?\s+percent\b",
        ],
        "CARDINAL": [r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|\d+(?:,\d{3})*)\b"],
        "QUANTITY": [r"\b\d+\s*(?:mg|ml|kg|km|mm|cm|mmHg|mcg|units?|doses?)\b"],
    }

    # Named entity gazetteers
    PERSON_TITLES  = {"Dr", "Mr", "Mrs", "Ms", "Prof", "Professor", "CEO", "CTO",
                      "President", "Sir", "Lord", "Judge", "Senator", "Governor",
                      "Director", "Officer", "Chief", "General", "Captain", "Mayor"}
    ORG_SUFFIXES   = {"Inc", "Corp", "Ltd", "LLC", "Co", "Company", "Corporation",
                      "Group", "Institute", "University", "College", "Hospital",
                      "Foundation", "Association", "Department", "Agency",
                      "Authority", "Bureau", "Commission", "Committee", "Council",
                      "Federation", "Organization", "Union", "Alliance", "Labs",
                      "Technologies", "Solutions", "Systems", "Services", "Trust"}
    GPE_WORDS      = {"Street", "Avenue", "Road", "Boulevard", "Drive", "Lane",
                      "Place", "Court", "Way", "Highway"}

    # Common countries & cities
    KNOWN_PLACES   = {
        "London", "Paris", "New York", "Tokyo", "Berlin", "Beijing", "Moscow",
        "Washington", "Austin", "Boston", "Chicago", "Los Angeles", "San Francisco",
        "Houston", "Seattle", "Atlanta", "Denver", "Miami", "Dallas",
        "England", "France", "Germany", "China", "Russia", "Japan", "India",
        "Australia", "Canada", "Italy", "Spain", "Brazil", "Mexico",
        "Texas", "California", "Florida", "New York", "Illinois", "Ohio",
        "Oxford", "Cambridge", "MIT", "Stanford", "Harvard",
    }

    # Event trigger words
    EVENT_TRIGGERS = {
        "TRANSACTION":  {"invest", "signed", "acquired", "bought", "sold", "paid",
                          "invested", "funding", "raised", "awarded", "granted", "donated"},
        "MEETING":      {"met", "visited", "attended", "joined", "gathered", "convened",
                          "discussed", "presented", "announced", "spoke"},
        "MEDICAL":      {"prescribed", "diagnosed", "treated", "admitted", "discharged",
                          "performed", "administered", "showed", "exhibited", "suffered",
                          "complained", "scheduled", "referred"},
        "EMPLOYMENT":   {"hired", "appointed", "promoted", "fired", "resigned", "retired",
                          "employed", "led", "managed", "headed", "oversaw"},
        "DISCOVERY":    {"discovered", "found", "identified", "detected", "revealed",
                          "confirmed", "demonstrated", "proved", "published", "reported"},
        "MOVEMENT":     {"moved", "traveled", "arrived", "departed", "visited",
                          "relocated", "transferred", "migrated"},
    }

    def extract_entities(self, text: str) -> List[Dict]:
        entities = []
        seen = set()

        # 1. Regex-based entities
        for label, patterns in self.PATTERNS.items():
            for pattern in patterns:
                for m in re.finditer(pattern, text, re.IGNORECASE):
                    span = (m.start(), m.end())
                    if span not in seen:
                        seen.add(span)
                        entities.append({
                            "text": m.group().strip(),
                            "label": label,
                            "start": m.start(),
                            "end": m.end(),
                        })

        # 2. Person & Org from capitalized sequences
        words = text.split()
        i = 0
        while i < len(words):
            w = re.sub(r"[^\w'-]", "", words[i])
            # Title-based person
            if w in self.PERSON_TITLES and i + 1 < len(words):
                j = i + 1
                name_parts = [words[i]]
                while j < len(words) and words[j][0].isupper() and \
                      re.sub(r"[^\w]", "", words[j]).isalpha():
                    name_parts.append(words[j])
                    j += 1
                if len(name_parts) > 1:
                    ent_text = " ".join(name_parts)
                    if ent_text not in {e["text"] for e in entities}:
                        start = text.find(ent_text)
                        entities.append({"text": ent_text, "label": "PERSON",
                                          "start": start, "end": start + len(ent_text)})
                i = max(j, i + 1); continue

            # Org-suffix based
            if w in self.ORG_SUFFIXES and i > 0:
                j = i - 1
                org_parts = []
                while j >= 0 and words[j][0].isupper():
                    org_parts.insert(0, words[j])
                    j -= 1
                org_parts.append(words[i])
                org_text = " ".join(org_parts)
                if org_text not in {e["text"] for e in entities}:
                    start = text.find(org_text)
                    entities.append({"text": org_text, "label": "ORG",
                                      "start": start, "end": start + len(org_text)})
                i += 1; continue

            # Known places
            if w in self.KNOWN_PLACES:
                if w not in {e["text"] for e in entities}:
                    start = text.find(w)
                    entities.append({"text": w, "label": "GPE",
                                      "start": start, "end": start + len(w)})
                i += 1; continue

            # Multi-word NNP sequences → PERSON or ORG heuristic
            if w and w[0].isupper() and len(w) > 1 and w.isalpha() and i > 0:
                j = i + 1
                cap_seq = [words[i]]
                while j < len(words) and len(words[j]) > 1 and words[j][0].isupper() and \
                      re.sub(r"[^\w]", "", words[j]).isalpha():
                    cap_seq.append(words[j])
                    j += 1
                if len(cap_seq) >= 2:
                    ent_text = " ".join(cap_seq)
                    if ent_text not in {e["text"] for e in entities}:
                        start = text.find(ent_text)
                        label = "PERSON" if len(cap_seq) <= 3 else "ORG"
                        entities.append({"text": ent_text, "label": label,
                                          "start": start, "end": start + len(ent_text)})
                i = max(j, i+1); continue
            i += 1

        # Sort by position
        entities.sort(key=lambda e: e.get("start", 0))
        # Remove duplicates
        seen_texts = set()
        deduped = []
        for e in entities:
            if e["text"] not in seen_texts:
                seen_texts.add(e["text"])
                deduped.append(e)
        return deduped

    def extract_events(self, text: str) -> List[Dict]:
        entities = self.extract_entities(text)
        persons  = [e["text"] for e in entities if e["label"] == "PERSON"]
        orgs     = [e["text"] for e in entities if e["label"] == "ORG"]
        places   = [e["text"] for e in entities if e["label"] == "GPE"]
        dates    = [e["text"] for e in entities if e["label"] == "DATE"]
        monies   = [e["text"] for e in entities if e["label"] == "MONEY"]

        events = []
        sents  = sent_tokenize(text)

        for sent in sents:
            words = word_tokenize(sent)
            for i, word in enumerate(words):
                low = word.lower()
                for ev_type, triggers in self.EVENT_TRIGGERS.items():
                    if low in triggers:
                        # Find nearest entities
                        agent   = next((p for p in persons if p in sent), None)
                        patient = next((o for o in orgs if o in sent), None)
                        location= next((pl for pl in places if pl in sent), None)
                        time    = next((d for d in dates if d in sent), None)
                        amount  = next((m for m in monies if m in sent), None)

                        events.append({
                            "trigger": word,
                            "event_type": ev_type,
                            "agent": agent,
                            "patient": patient or amount,
                            "location": location,
                            "time": time,
                            "sentence": sent[:100] + "..." if len(sent) > 100 else sent,
                        })
                        break

        return events

    def fill_template(self, text: str) -> Dict:
        entities = self.extract_entities(text)
        events   = self.extract_events(text)

        persons = [e["text"] for e in entities if e["label"] == "PERSON"]
        orgs    = [e["text"] for e in entities if e["label"] == "ORG"]
        places  = [e["text"] for e in entities if e["label"] == "GPE"]
        dates   = [e["text"] for e in entities if e["label"] == "DATE"]
        times   = [e["text"] for e in entities if e["label"] == "TIME"]
        monies  = [e["text"] for e in entities if e["label"] == "MONEY"]
        percs   = [e["text"] for e in entities if e["label"] == "PERCENT"]
        quants  = [e["text"] for e in entities if e["label"] == "QUANTITY"]

        ev = events[0] if events else {}

        return {
            "event": {
                "EVENT_TYPE":  ev.get("event_type", "—"),
                "TRIGGER":     ev.get("trigger", "—"),
                "AGENT":       ev.get("agent", persons[0] if persons else "—"),
                "PATIENT":     ev.get("patient", orgs[0] if orgs else "—"),
                "LOCATION":    ev.get("location", places[0] if places else "—"),
                "DATE":        dates[0] if dates else "—",
                "TIME":        times[0] if times else "—",
                "AMOUNT":      monies[0] if monies else "—",
                "PERCENT":     percs[0] if percs else "—",
            },
            "entity": {
                "PERSON_1":    persons[0] if len(persons) > 0 else "—",
                "PERSON_2":    persons[1] if len(persons) > 1 else "—",
                "ORGANIZATION":orgs[0] if orgs else "—",
                "LOCATION":    places[0] if places else "—",
                "DATE":        dates[0] if dates else "—",
                "MONETARY_VAL":monies[0] if monies else "—",
                "QUANTITY":    quants[0] if quants else "—",
                "PERCENTAGE":  percs[0] if percs else "—",
            },
        }


# ─────────────────────────────────────────────────────────────────────────────
# 6.  RELATION EXTRACTOR
# ─────────────────────────────────────────────────────────────────────────────
class RelationExtractor:
    """
    Extracts subject-relation-object triples using pattern matching
    and entity proximity.
    """

    RELATION_PATTERNS = [
        # LOCATED_IN
        (r"(\b[A-Z][a-zA-Z]+(?:\s[A-Z][a-zA-Z]+)*)\s+(?:in|at|from|based in)\s+"
         r"([A-Z][a-zA-Z]+(?:,?\s[A-Z][a-zA-Z]+)*)", "LOCATED_IN", 0.85),
        # WORKS_FOR / AFFILIATED_WITH
        (r"(\b(?:Dr|Mr|Ms|Prof)\.?\s+[A-Z][a-z]+(?:\s[A-Z][a-z]+)*)\b.{0,30}"
         r"\b(at|from|of)\b.{0,20}([A-Z][a-zA-Z]+(?:\s[A-Z][a-zA-Z]+)*)", "AFFILIATED_WITH", 0.80),
        # HAS_AMOUNT
        (r"([A-Z][a-zA-Z]+(?:\s[A-Z][a-zA-Z]+)*)\s+.{0,40}(\$[\d,]+(?:\.\d+)?"
         r"\s*(?:billion|million|thousand)?)", "HAS_AMOUNT", 0.90),
        # FOUNDED / CEO_OF
        (r"([A-Z][a-zA-Z]+(?:\s[A-Z][a-zA-Z]+)?)\s+(?:CEO|founder|president|"
         r"chairman|director)\s+(?:of\s+)?([A-Z][a-zA-Z]+(?:\s[A-Z][a-zA-Z]+)*)",
         "CEO_OF", 0.88),
        # SCHEDULED_ON
        (r"(.{5,40})\s+(?:scheduled|planned|set)\s+for\s+"
         r"((?:January|February|March|April|May|June|July|August|September|"
         r"October|November|December)\s+\d{1,2},?\s+\d{4})", "SCHEDULED_ON", 0.82),
        # PART_OF
        (r"([A-Z][a-zA-Z]+(?:\s[A-Z][a-zA-Z]+)*)\s+(?:part of|member of|"
         r"division of|branch of|subsidiary of)\s+([A-Z][a-zA-Z]+(?:\s[A-Z][a-zA-Z]+)*)",
         "PART_OF", 0.78),
        # TREATED_WITH
        (r"([A-Z][a-zA-Z]+(?:\s[A-Z][a-zA-Z]+)*)\s+(?:prescribed|treated with|"
         r"administered|given)\s+([a-zA-Z0-9]+(?:\s[a-zA-Z0-9]+)?)",
         "TREATED_WITH", 0.85),
    ]

    def extract(self, text: str) -> List[Dict]:
        relations = []
        for pattern, rel_type, conf in self.RELATION_PATTERNS:
            for m in re.finditer(pattern, text, re.IGNORECASE):
                groups = [g.strip() for g in m.groups() if g and g.strip()]
                if len(groups) >= 2:
                    relations.append({
                        "subject": groups[0][:50],
                        "relation": rel_type,
                        "object": groups[-1][:50],
                        "confidence": conf,
                        "pattern": pattern[:40] + "…",
                    })
        return relations


# ─────────────────────────────────────────────────────────────────────────────
# 7.  TEMPORAL EXTRACTOR
# ─────────────────────────────────────────────────────────────────────────────
class TemporalExtractor:
    """Extracts and normalizes temporal expressions (TIMEX3 style)."""

    MONTHS = {
        "january": "01", "february": "02", "march": "03", "april": "04",
        "may": "05", "june": "06", "july": "07", "august": "08",
        "september": "09", "october": "10", "november": "11", "december": "12",
        "jan": "01", "feb": "02", "mar": "03", "apr": "04",
        "jun": "06", "jul": "07", "aug": "08", "sep": "09",
        "oct": "10", "nov": "11", "dec": "12",
    }

    PATTERNS = [
        # Full date: March 15, 2024
        (r"\b(January|February|March|April|May|June|July|August|September|"
         r"October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
         r"\.?\s+(\d{1,2}),?\s+(\d{4})\b",
         "DATE", lambda m: f"{m.group(3)}-{TemporalExtractor.MONTHS.get(m.group(1).lower()[:3],'??')}-{int(m.group(2)):02d}"),
        # Year only: 2024
        (r"\b(20[012]\d|19[89]\d)\b", "YEAR",
         lambda m: m.group(1)),
        # Time: 9:00 AM
        (r"\b(\d{1,2}:\d{2}\s*(?:AM|PM|am|pm))\b", "TIME",
         lambda m: m.group(1)),
        # Duration: three years, 6 months
        (r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
         r"(year|month|week|day|hour|minute|second)s?\b",
         "DURATION", lambda m: f"P{m.group(1).upper()}{m.group(2)[0].upper()}"),
        # Relative: last Tuesday, next month
        (r"\b(last|next|this|previous|upcoming|recent|former|current)\s+"
         r"(week|month|year|Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\b",
         "RELATIVE", lambda m: f"REL:{m.group(1).upper()}_{m.group(2).upper()}"),
    ]

    def extract(self, text: str) -> List[Dict]:
        results = []
        seen = set()
        for pattern, typ, normalizer in self.PATTERNS:
            for m in re.finditer(pattern, text, re.IGNORECASE):
                if m.group() in seen:
                    continue
                seen.add(m.group())
                try:
                    normalized = normalizer(m)
                except Exception:
                    normalized = m.group()
                results.append({
                    "text": m.group().strip(),
                    "type": typ,
                    "normalized": normalized,
                    "start": m.start(),
                })
        results.sort(key=lambda x: x["start"])
        return results


# ─────────────────────────────────────────────────────────────────────────────
# 8.  QUESTION ANSWERING SYSTEM
# ─────────────────────────────────────────────────────────────────────────────
class QASystem:
    """Extractive QA using entity & pattern matching."""

    WH_PATTERNS = [
        (r"\bwho\b", ["PERSON"]),
        (r"\bwhere\b", ["GPE", "LOC", "FAC"]),
        (r"\bwhen\b", ["DATE", "TIME"]),
        (r"\bhow much\b|\bhow many\b|\bwhat amount\b", ["MONEY", "PERCENT", "CARDINAL", "QUANTITY"]),
        (r"\bwhat\b", ["ORG", "PERSON", "GPE", "DATE"]),
        (r"\bwhich\b", ["ORG", "PERSON", "GPE"]),
        (r"\bhow\b", []),
    ]

    def answer(self, question: str, context: str) -> Dict:
        ie = InformationExtractor()
        entities = ie.extract_entities(context)
        sents    = sent_tokenize(context)

        q_low = question.lower()
        target_labels = []
        for pattern, labels in self.WH_PATTERNS:
            if re.search(pattern, q_low):
                target_labels = labels
                break

        # Find most relevant sentence
        q_words = set(re.sub(r"[^\w\s]", "", q_low).split()) - \
                  {"is", "the", "a", "an", "in", "of", "to", "what", "who",
                   "where", "when", "how", "which", "was", "were", "did", "do"}

        best_sent, best_overlap = sents[0] if sents else context, 0
        for s in sents:
            s_words = set(s.lower().split())
            overlap = len(q_words & s_words)
            if overlap > best_overlap:
                best_overlap = overlap
                best_sent = s

        # Extract answer entity from best sentence
        relevant_ents = [e for e in entities
                         if e["label"] in target_labels and e["text"] in best_sent]
        if not relevant_ents:
            relevant_ents = [e for e in entities if e["text"] in best_sent]

        if relevant_ents:
            answer = relevant_ents[0]["text"]
            conf   = 0.75 + min(0.2, best_overlap * 0.05)
            method = "Entity-aware extraction"
        elif best_sent:
            answer = best_sent[:120] + ("…" if len(best_sent) > 120 else "")
            conf   = 0.40
            method = "Sentence retrieval"
        else:
            answer = "Unable to find answer in the provided text."
            conf   = 0.10
            method = "No match"

        return {"answer": answer, "confidence": min(conf, 0.99), "method": method,
                "context_sentence": best_sent}

    def suggest_questions(self, text: str) -> List[str]:
        ie = InformationExtractor()
        entities = ie.extract_entities(text)
        questions = []

        persons = [e["text"] for e in entities if e["label"] == "PERSON"][:2]
        orgs    = [e["text"] for e in entities if e["label"] == "ORG"][:1]
        places  = [e["text"] for e in entities if e["label"] == "GPE"][:1]
        dates   = [e["text"] for e in entities if e["label"] == "DATE"][:1]
        monies  = [e["text"] for e in entities if e["label"] == "MONEY"][:1]

        if persons: questions.append(f"Who is {persons[0]}?")
        if orgs:    questions.append(f"What does {orgs[0]} do?")
        if places:  questions.append(f"Where is {places[0]}?")
        if dates:   questions.append(f"What happened on {dates[0]}?")
        if monies:  questions.append(f"What is the {monies[0]} for?")
        if len(persons) > 1:
            questions.append(f"What is the relationship between {persons[0]} and {persons[1]}?")

        return questions[:5]


# ─────────────────────────────────────────────────────────────────────────────
# 9.  COREFERENCE RESOLVER
# ─────────────────────────────────────────────────────────────────────────────
class CorefResolver:
    """Simple pronoun-based coreference resolution."""

    MALE_PRONOUNS   = {"he", "him", "his", "himself"}
    FEMALE_PRONOUNS = {"she", "her", "hers", "herself"}
    PLURAL_PRONOUNS = {"they", "them", "their", "theirs", "themselves"}
    NEUT_PRONOUNS   = {"it", "its", "itself"}

    def resolve(self, text: str) -> List[Dict]:
        ie      = InformationExtractor()
        entities = ie.extract_entities(text)
        tokens   = word_tokenize(text)

        persons = [e["text"] for e in entities if e["label"] == "PERSON"]
        orgs    = [e["text"] for e in entities if e["label"] == "ORG"]
        chains  = []

        if persons:
            # Male / Female heuristic — just link pronouns to first persons found
            for i, person in enumerate(persons[:3]):
                mentions = [person]
                # Add pronouns found in text
                for tok in tokens:
                    if tok.lower() in self.MALE_PRONOUNS | self.FEMALE_PRONOUNS:
                        if tok not in mentions:
                            mentions.append(tok)
                if len(mentions) > 1:
                    chains.append({"entity": person, "mentions": mentions, "type": "PERSON"})

        if orgs:
            for org in orgs[:2]:
                mentions = [org]
                for tok in tokens:
                    if tok.lower() in self.NEUT_PRONOUNS and tok not in mentions:
                        mentions.append(tok)
                if len(mentions) > 1:
                    chains.append({"entity": org, "mentions": mentions, "type": "ORG"})

        # Plural chains
        plur_mentions = [t for t in tokens if t.lower() in self.PLURAL_PRONOUNS]
        if plur_mentions and len(persons) > 1:
            chains.append({
                "entity": " & ".join(persons[:2]),
                "mentions": plur_mentions,
                "type": "PLURAL",
            })

        return chains


# ─────────────────────────────────────────────────────────────────────────────
# 10. SENTIMENT ANALYZER
# ─────────────────────────────────────────────────────────────────────────────
class SentimentAnalyzer:
    """Lexicon-based sentiment analysis."""

    POSITIVE = {
        "good": 0.7, "great": 0.9, "excellent": 0.95, "outstanding": 0.95,
        "innovative": 0.8, "benefit": 0.7, "success": 0.85, "improve": 0.75,
        "advance": 0.7, "positive": 0.8, "effective": 0.75, "efficient": 0.7,
        "safe": 0.65, "healthy": 0.7, "strong": 0.65, "recovery": 0.8,
        "discovery": 0.8, "breakthrough": 0.9, "novel": 0.7, "promising": 0.75,
        "accurate": 0.7, "significant": 0.6, "awarded": 0.75, "invest": 0.6,
        "growth": 0.7, "increase": 0.6, "best": 0.85, "new": 0.4, "open": 0.5,
    }

    NEGATIVE = {
        "bad": -0.7, "poor": -0.65, "severe": -0.7, "pain": -0.8,
        "failure": -0.85, "risk": -0.6, "dangerous": -0.85, "adverse": -0.75,
        "critical": -0.7, "penalty": -0.8, "failure": -0.85, "crisis": -0.9,
        "decline": -0.7, "decrease": -0.6, "loss": -0.7, "problem": -0.65,
        "issue": -0.5, "concern": -0.55, "dispute": -0.65, "conflict": -0.75,
        "complication": -0.7, "damage": -0.8, "harm": -0.85, "death": -0.95,
        "disease": -0.8, "injury": -0.8, "attack": -0.85,
    }

    NEGATORS = {"not", "no", "never", "neither", "nor", "without", "n't", "hardly", "barely"}
    INTENSIFIERS = {"very": 1.3, "extremely": 1.5, "highly": 1.3, "quite": 1.1,
                    "rather": 1.1, "severely": 1.4, "significantly": 1.3}

    def analyze(self, text: str) -> Dict:
        sents = sent_tokenize(text)
        sent_results = []
        all_scores = []

        for s in sents:
            score = self._score_sentence(s)
            sent_results.append({"text": s, "score": round(score, 3)})
            all_scores.append(score)

        overall = sum(all_scores) / len(all_scores) if all_scores else 0.0
        label = "Positive 😊" if overall > 0.05 else "Negative 😟" if overall < -0.05 else "Neutral 😐"

        # Subjectivity: presence of opinion words
        words = word_tokenize(text.lower())
        opinion_count = sum(1 for w in words if w in self.POSITIVE or w in self.NEGATIVE)
        subjectivity  = min(opinion_count / max(len(words), 1) * 3, 1.0)

        return {
            "label": label,
            "score": round(overall, 4),
            "subjectivity": round(subjectivity, 3),
            "sentences": sent_results,
        }

    def _score_sentence(self, sentence: str) -> float:
        tokens = word_tokenize(sentence.lower())
        score  = 0.0
        negate = False
        intensifier = 1.0

        for tok in tokens:
            if tok in self.NEGATORS:
                negate = True; continue
            intensifier = self.INTENSIFIERS.get(tok, intensifier)
            if tok in self.POSITIVE:
                s = self.POSITIVE[tok] * intensifier
                score += -s if negate else s
                negate = False; intensifier = 1.0
            elif tok in self.NEGATIVE:
                s = self.NEGATIVE[tok] * intensifier
                score += -s if negate else s
                negate = False; intensifier = 1.0

        return max(-1.0, min(1.0, score))


# ─────────────────────────────────────────────────────────────────────────────
# 11. TEXT SUMMARIZER
# ─────────────────────────────────────────────────────────────────────────────
class TextSummarizer:
    """Extractive text summarization using TF-IDF, lead, and keyword methods."""

    STOPWORDS = {
        "a", "an", "the", "is", "in", "on", "at", "to", "for", "of", "and",
        "or", "but", "as", "be", "was", "were", "are", "been", "has", "have",
        "had", "do", "did", "will", "would", "could", "should", "may", "might",
        "this", "that", "these", "those", "it", "its", "he", "she", "they",
        "we", "i", "you", "my", "your", "his", "her", "our", "their",
        "with", "by", "from", "about", "into", "through", "between",
        "after", "before", "during", "while", "also", "not", "no", "just",
    }

    def summarize(self, text: str, method: str = "Extractive (TF-IDF)", ratio: float = 0.3) -> Dict:
        sents = sent_tokenize(text)
        if len(sents) <= 1:
            return {
                "text": text,
                "original_words": len(text.split()),
                "summary_words": len(text.split()),
                "compression": 1.0,
                "keywords": self._keywords(text),
            }

        n_keep = max(1, round(len(sents) * ratio))

        if "Lead" in method:
            selected = sents[:n_keep]
        elif "Keyword" in method:
            kw = set(self._keywords(text))
            scored = [(sum(1 for w in word_tokenize(s.lower()) if w in kw), i, s)
                      for i, s in enumerate(sents)]
            scored.sort(key=lambda x: -x[0])
            selected = [s for _, _, s in sorted(scored[:n_keep], key=lambda x: x[1])]
        else:
            # TF-IDF
            tf   = self._tf(sents)
            idf  = self._idf(sents)
            scored = []
            for i, s in enumerate(sents):
                words = [w for w in word_tokenize(s.lower()) if w not in self.STOPWORDS and w.isalpha()]
                score = sum(tf[i].get(w, 0) * idf.get(w, 0) for w in words)
                scored.append((score, i, s))
            scored.sort(key=lambda x: -x[0])
            selected = [s for _, _, s in sorted(scored[:n_keep], key=lambda x: x[1])]

        summary_text = " ".join(selected)
        return {
            "text": summary_text,
            "original_words": len(text.split()),
            "summary_words": len(summary_text.split()),
            "compression": round(len(summary_text.split()) / max(len(text.split()), 1), 2),
            "keywords": self._keywords(text),
        }

    def _tf(self, sents: List[str]) -> List[Dict[str, float]]:
        result = []
        for s in sents:
            words = [w for w in word_tokenize(s.lower())
                     if w not in self.STOPWORDS and w.isalpha()]
            freq  = Counter(words)
            total = max(len(words), 1)
            result.append({w: c / total for w, c in freq.items()})
        return result

    def _idf(self, sents: List[str]) -> Dict[str, float]:
        N   = len(sents)
        df  = Counter()
        for s in sents:
            words = set(word_tokenize(s.lower()))
            for w in words:
                if w not in self.STOPWORDS and w.isalpha():
                    df[w] += 1
        return {w: math.log(N / (c + 1)) for w, c in df.items()}

    def _keywords(self, text: str, top_n: int = 8) -> List[str]:
        words = [w.lower() for w in word_tokenize(text)
                 if w.isalpha() and len(w) > 3 and w.lower() not in self.STOPWORDS]
        freq = Counter(words)
        return [w for w, _ in freq.most_common(top_n)]


# ─────────────────────────────────────────────────────────────────────────────
# 12. NLP ENGINE (facade)
# ─────────────────────────────────────────────────────────────────────────────
class NLPEngine:
    """Facade to all NLP components."""
    def __init__(self):
        self.pos_tagger  = POSTagger()
        self.hmm         = HMMTagger()
        self.parser      = PCFGParser()
        self.dep_parser  = DependencyParser()
        self.ie          = InformationExtractor()
        self.re_extractor= RelationExtractor()
        self.te          = TemporalExtractor()
        self.qa          = QASystem()
        self.coref       = CorefResolver()
        self.sentiment   = SentimentAnalyzer()
        self.summarizer  = TextSummarizer()

    def full_pipeline(self, text: str) -> Dict:
        tokens   = self.pos_tagger.tokenize(text)
        tags     = self.pos_tagger.pos_tag(tokens)
        return {
            "tokens":    tokens,
            "pos_tags":  tags,
            "entities":  self.ie.extract_entities(text),
            "events":    self.ie.extract_events(text),
            "relations": self.re_extractor.extract(text),
            "temporals": self.te.extract(text),
            "sentiment": self.sentiment.analyze(text),
            "summary":   self.summarizer.summarize(text),
            "viterbi":   self.hmm.viterbi(tokens[:10]),
        }
