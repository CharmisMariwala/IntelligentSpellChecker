"""
Member 2 - Intelligent NLP Spell Checker
========================================
Drop this file into Member 1's Flask project beside app.py.

Public integration API:
    from nlp_spellchecker import correct_text, analyze_text

    corrected = correct_text("I recieved teh mesage.")
    details = analyze_text("I recieved teh mesage.")

The engine combines:
- frequency-vocabulary lookup and custom edit-distance candidate generation
- custom Soundex-style phonetic similarity
- lexical similarity and word-frequency ranking
- lightweight context rules for common real-word confusions
- protection for acronyms, numbers, likely proper nouns and domain vocabulary

This is a lightweight educational implementation, not a production-grade
language model. Real-word detection uses transparent rules and should be
evaluated against the group's labelled dataset.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Dict, List, Optional, Tuple

try:
    from wordfreq import zipf_frequency as _zipf_frequency, top_n_list as _top_n_list
except ImportError:
    _zipf_frequency = None
    _top_n_list = None


# Extend this set with project- or course-specific terms.
DEFAULT_DOMAIN_TERMS = {
    "nlp", "api", "apis", "http", "https", "json", "xml", "sql", "nosql",
    "python", "flask", "javascript", "html", "css", "github", "git",
    "machinelearning", "deeplearning", "tensorflow", "pytorch", "bert",
    "gpt", "llm", "rag", "embedding", "embeddings", "tokenization",
    "tokenisation", "kubernetes", "docker", "microservice", "microservices",
    "mongodb", "postgresql", "mysql", "oracle", "kafka", "java", "javascript",
    "frontend", "backend", "devops", "ml", "ai", "cpu", "gpu", "ram",
    "ehr", "ecg", "mri", "ct", "iv", "bp", "bpm", "mg", "ml",
    # Organization and product names commonly used in NLP/AI projects.
    "openai", "chatgpt", "copilot", "github",
}

# High-confidence non-word spelling corrections. These are checked before
# dictionary membership because some misspellings (for example, "teh") may
# appear in frequency dictionaries as informal or noisy tokens.
COMMON_MISSPELLINGS = {
    "recieved": "received",
    "teh": "the",
    "mesage": "message",
}

# Common real-word confusions. Rules are intentionally conservative.
CONFUSION_SETS = {
    "their": {"their", "there", "they're"},
    "there": {"their", "there", "they're"},
    "they're": {"their", "there", "they're"},
    "your": {"your", "you're"},
    "you're": {"your", "you're"},
    "its": {"its", "it's"},
    "it's": {"its", "it's"},
    "to": {"to", "too", "two"},
    "too": {"to", "too", "two"},
    "two": {"to", "too", "two"},
    "then": {"then", "than"},
    "than": {"then", "than"},
    "were": {"were", "where"},
    "where": {"were", "where"},
    "lose": {"lose", "loose"},
    "loose": {"lose", "loose"},
    "form": {"form", "from"},
    "from": {"form", "from"},
    "affect": {"affect", "effect"},
    "effect": {"affect", "effect"},
}

TOKEN_RE = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?|\d+(?:\.\d+)?|\s+|[^\w\s]", re.UNICODE)
WORD_RE = re.compile(r"^[A-Za-z]+(?:['’][A-Za-z]+)?$")


def _soundex(word: str) -> str:
    """Small Soundex implementation used as a phonetic back-off."""
    word = re.sub(r"[^A-Za-z]", "", word).upper()
    if not word:
        return ""
    groups = {
        **dict.fromkeys("BFPV", "1"),
        **dict.fromkeys("CGJKQSXZ", "2"),
        **dict.fromkeys("DT", "3"),
        "L": "4", **dict.fromkeys("MN", "5"), "R": "6",
    }
    first = word[0]
    digits = []
    previous = groups.get(first, "")
    for char in word[1:]:
        code = groups.get(char, "")
        if code and code != previous:
            digits.append(code)
        previous = code
    return (first + "".join(digits) + "000")[:4]


def _phonetic_similarity(a: str, b: str) -> float:
    sa, sb = _soundex(a), _soundex(b)
    if not sa or not sb:
        return 0.0
    return 1.0 if sa == sb else SequenceMatcher(None, sa, sb).ratio()


def _frequency_score(word: str) -> float:
    if _zipf_frequency is None:
        return 0.5
    # Zipf frequency is approximately 0-7; normalize to 0-1.
    return max(0.0, min(1.0, _zipf_frequency(word.lower(), "en") / 7.0))


def _context_score(candidate: str, left: str, right: str) -> float:
    """
    Lightweight contextual plausibility proxy.
    Uses the candidate's general frequency and local collocation frequency.
    It is not a transformer or trained contextual language model.
    """
    if _zipf_frequency is None:
        return 0.5
    phrase_scores = []
    if left:
        phrase_scores.append(_zipf_frequency((left + " " + candidate).lower(), "en"))
    if right:
        phrase_scores.append(_zipf_frequency((candidate + " " + right).lower(), "en"))
    if not phrase_scores:
        return _frequency_score(candidate)
    # Pair phrase Zipf values tend to be lower than single-word values.
    return max(0.0, min(1.0, max(phrase_scores) / 5.0))


class IntelligentSpellChecker:
    """Dictionary + phonetic + context-aware candidate ranker."""

    def __init__(
        self,
        language: str = "en",
        domain_terms: Optional[set] = None,
        confidence_threshold: float = 0.58,
        max_candidates: int = 5,
    ):
        if _top_n_list is None:
            raise ImportError(
                "Missing dependency 'wordfreq'. Install requirements with "
                "`pip install -r requirements-member2.txt`."
            )
        self.vocabulary = set(_top_n_list(language, 50000))
        self.vocabulary.update(DEFAULT_DOMAIN_TERMS)
        self.domain_terms = {w.lower() for w in (domain_terms or set())}
        self.domain_terms.update(DEFAULT_DOMAIN_TERMS)
        self.confidence_threshold = confidence_threshold
        self.max_candidates = max_candidates

    def add_domain_terms(self, terms):
        """Add project vocabulary at runtime, e.g. checker.add_domain_terms({...})."""
        new_terms = {str(t).lower() for t in terms if str(t).strip()}
        self.domain_terms.update(new_terms)
        self.vocabulary.update(new_terms)

    @staticmethod
    def _edits1(word: str) -> set:
        letters = "abcdefghijklmnopqrstuvwxyz"
        splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
        deletes = [left + right[1:] for left, right in splits if right]
        transposes = [left + right[1] + right[0] + right[2:]
                      for left, right in splits if len(right) > 1]
        replaces = [left + c + right[1:] for left, right in splits
                    if right for c in letters]
        inserts = [left + c + right for left, right in splits for c in letters]
        return set(deletes + transposes + replaces + inserts)

    def _is_protected(self, token: str, position: int) -> Tuple[bool, str]:
        clean = token.strip(".,!?;:()[]{}\"'“”‘’")
        lower = clean.lower()
        if not clean or not WORD_RE.match(clean):
            return True, "not_a_word"
        if lower in self.domain_terms:
            return True, "domain_vocabulary"
        # Protect mixed-case technical names and product names even when they
        # occur at the beginning of a sentence (e.g. OpenAI, ChatGPT, PyTorch).
        if any(ch.isupper() for ch in clean[1:]):
            return True, "mixed_case_proper_noun_or_product"
        if any(ch.isdigit() for ch in clean):
            return True, "alphanumeric_or_identifier"
        if clean.isupper() and len(clean) > 1:
            return True, "abbreviation_or_acronym"
        # Capitalized words away from sentence start are likely proper nouns.
        if position > 0 and clean[0].isupper():
            return True, "possible_proper_noun"
        return False, ""

    def _generate_candidates(self, word: str) -> List[str]:
        word = word.lower()
        candidates = self._edits1(word) & self.vocabulary

        # Search edit distance two only when edit-distance-one gives no result.
        # This covers common insertion, deletion, substitution and transposition
        # errors while keeping candidate generation bounded.
        if not candidates:
            for intermediate in sorted(self._edits1(word)):
                candidates.update(self._edits1(intermediate) & self.vocabulary)
                if len(candidates) >= 100:
                    break

        # Phonetic back-off for misspellings whose intended word is not close
        # under edit distance. Limit scan to the 50k-word frequency vocabulary.
        if len(candidates) < 3:
            target = _soundex(word)
            if target:
                for known in self.vocabulary:
                    if len(known) < 2 or abs(len(known) - len(word)) > 2:
                        continue
                    if known != word and _soundex(known) == target:
                        candidates.add(known)
                        if len(candidates) >= 80:
                            break

        candidates.discard(word)
        return list(candidates)

    def _rank_candidates(self, word: str, candidates: List[str],
                         left: str = "", right: str = "") -> List[Dict]:
        ranked = []
        for candidate in candidates:
            lexical = SequenceMatcher(None, word.lower(), candidate.lower()).ratio()
            phonetic = _phonetic_similarity(word, candidate)
            frequency = _frequency_score(candidate)
            context = _context_score(candidate, left, right)

            # Transparent weighted score; all components are normalized 0-1.
            score = (0.40 * lexical + 0.20 * phonetic +
                     0.15 * frequency + 0.25 * context)
            ranked.append({
                "word": candidate,
                "score": round(score, 4),
                "lexical_similarity": round(lexical, 4),
                "phonetic_similarity": round(phonetic, 4),
                "frequency_score": round(frequency, 4),
                "context_score": round(context, 4),
            })
        ranked.sort(key=lambda item: item["score"], reverse=True)
        return ranked[: self.max_candidates]

    @staticmethod
    def _real_word_rule(word: str, left: str, right: str) -> Optional[str]:
        """Return a likely intended replacement for selected common confusions."""
        w, l, r = word.lower(), left.lower(), right.lower()

        if w == "your" and r in {"welcome", "right", "wrong"}:
            return "you're"
        if w == "you're" and (r in {"car", "book", "house", "report", "team"}):
            return "your"
        if w == "their" and r in {"is", "was", "has"}:
            return "there"
        if w == "there" and r in {"car", "book", "house", "team", "report"} and l in {"is", "was", "are", "were"}:
            return "their"
        if w == "it's" and r in {"color", "colour", "name", "value", "result"}:
            return "its"
        if w == "its" and r in {"raining", "working", "important", "available"}:
            return "it's"
        if w == "to" and r in {"much", "many", "quickly", "slowly"}:
            return "too"
        if w == "two" and r in {"the", "a", "an", "school", "office", "home"} and l in {"went", "go", "going", "sent"}:
            return "to"
        if w == "then" and l in {"better", "rather", "more", "less", "bigger", "smaller"}:
            return "than"
        if w == "where" and l in {"they", "we", "you", "i"} and r in {"going", "live", "work", "study"}:
            return "were"
        if w == "loose" and l in {"i", "we", "they", "you"} and r in {"the", "my", "his", "her", "our"}:
            return "lose"
        if w == "from" and l in {"fill", "filled", "download", "copied"}:
            return "form"
        return None

    def analyze_text(self, text: str) -> Dict:
        if not isinstance(text, str):
            raise TypeError("text must be a string")

        tokens = TOKEN_RE.findall(text)
        words = [t for t in tokens if WORD_RE.match(t)]
        word_positions = []
        wi = 0
        for i, token in enumerate(tokens):
            if WORD_RE.match(token):
                word_positions.append((i, wi, token))
                wi += 1

        issues = []
        replacements = {}
        for seq_index, (token_index, word_index, token) in enumerate(word_positions):
            word = token.lower()
            left = words[word_index - 1] if word_index > 0 else ""
            right = words[word_index + 1] if word_index + 1 < len(words) else ""

            protected, reason = self._is_protected(token, word_index)
            if protected:
                continue

            known_typo_replacement = COMMON_MISSPELLINGS.get(word)
            real_word_replacement = self._real_word_rule(word, left, right)
            is_known = word in self.vocabulary
            error_type = None
            candidates = []

            if known_typo_replacement:
                error_type = "non_word"
                ranked = self._rank_candidates(
                    word, [known_typo_replacement], left, right
                )
                if ranked:
                    # Explicit, reviewed typo pairs are high-confidence rules.
                    ranked[0]["score"] = max(ranked[0]["score"], 0.95)
                    ranked[0]["reason"] = "common_misspelling_dictionary_rule"
                    candidates = ranked
            elif real_word_replacement:
                error_type = "real_word_contextual"
                ranked = self._rank_candidates(
                    word, [real_word_replacement], left, right
                )
                if ranked:
                    ranked[0]["score"] = max(ranked[0]["score"], 0.72)
                    ranked[0]["reason"] = "common_context_confusion_rule"
                    candidates = ranked
            elif not is_known:
                error_type = "non_word"
                raw_candidates = self._generate_candidates(word)
                candidates = self._rank_candidates(word, raw_candidates, left, right)

            if error_type:
                best = candidates[0] if candidates else None
                accepted = bool(best and best["score"] >= self.confidence_threshold)
                suggested = best["word"] if accepted else token
                if accepted:
                    replacements[token_index] = suggested
                issues.append({
                    "token": token,
                    "position": token_index,
                    "word_index": word_index,
                    "error_type": error_type,
                    "left_context": left,
                    "right_context": right,
                    "candidates": candidates,
                    "recommended": suggested,
                    "confidence": best["score"] if best else 0.0,
                    "corrected": accepted,
                    "decision": "correct" if accepted else "retain_original",
                })

        corrected_tokens = list(tokens)
        for token_index, replacement in replacements.items():
            original = corrected_tokens[token_index]
            if original[:1].isupper():
                replacement = replacement.capitalize()
            corrected_tokens[token_index] = replacement

        corrected_text = "".join(corrected_tokens)
        return {
            "original": text,
            "corrected": corrected_text,
            "issues": issues,
            "has_errors": bool(issues),
            "confidence_threshold": self.confidence_threshold,
        }

    def correct_text(self, text: str) -> str:
        """Backward-compatible API expected by Member 1's app.py."""
        return self.analyze_text(text)["corrected"]


_DEFAULT_CHECKER = None


def _get_default_checker() -> IntelligentSpellChecker:
    global _DEFAULT_CHECKER
    if _DEFAULT_CHECKER is None:
        _DEFAULT_CHECKER = IntelligentSpellChecker()
    return _DEFAULT_CHECKER


def configure_spellchecker(domain_terms=None, confidence_threshold=0.58):
    """Optional one-time configuration hook for the Flask application."""
    global _DEFAULT_CHECKER
    _DEFAULT_CHECKER = IntelligentSpellChecker(
        domain_terms=set(domain_terms or []),
        confidence_threshold=confidence_threshold,
    )
    return _DEFAULT_CHECKER


def correct_text(text: str) -> str:
    """Simple integration function: returns corrected text."""
    return _get_default_checker().correct_text(text)


def analyze_text(text: str) -> Dict:
    """Detailed integration function: returns JSON-serializable analysis."""
    return _get_default_checker().analyze_text(text)
