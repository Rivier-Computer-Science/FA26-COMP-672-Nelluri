"""Text normalization, PII scrubbing, and tokenization (textbook Ch. 2).

Design notes for the report:
- NFKC unicode normalization folds look-alike characters (e.g. full-width letters, ligatures)
  so that the same skill is not split into different vocabulary entries.
- Emails, URLs and phone numbers are removed: they identify people and carry no skill signal.
  Names cannot be removed reliably with regular expressions; see README (privacy).
- The lexical tokenizer keeps technical tokens intact: "c++", "c#", "node.js", "ci/cd" would be
  broken into meaningless pieces ("c", "node", "js") by a default \\w+ tokenizer.
- The dense model does NOT use this tokenizer; it uses its own WordPiece tokenizer on the
  normalized text. Only the lexical systems depend on these choices.
"""
from __future__ import annotations

import re
import unicodedata

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
PHONE_CANDIDATE_RE = re.compile(r"\+?\(?\d[\d\s().-]{7,}\d")
WHITESPACE_RE = re.compile(r"\s+")

# a token is letters/digits, optionally followed by '+'/'#' (c++, c#) or by
# '.', '-' or '/' joined pieces (node.js, scikit-learn, ci/cd)
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[+#]+|(?:[./-][a-z0-9]+)+)?")


def _scrub_phone(match: re.Match) -> str:
    # Only treat as a phone number if it has >= 10 digits. This keeps date ranges
    # like "2015 - 2019" (8 digits), which matter for experience, untouched.
    digits = sum(ch.isdigit() for ch in match.group(0))
    return " " if digits >= 10 else match.group(0)


def scrub_pii(text: str) -> str:
    text = EMAIL_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = PHONE_CANDIDATE_RE.sub(_scrub_phone, text)
    return text


def normalize(text) -> str:
    """Canonical text used by every system. Safe on None / NaN / non-strings."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = scrub_pii(text)
    return WHITESPACE_RE.sub(" ", text).strip()


def tokenize(text: str) -> list[str]:
    """Lexical tokenizer for TF-IDF and BM25: lowercase, technical-token aware, stopwords removed."""
    tokens = TOKEN_RE.findall(text.lower())
    # strip trailing punctuation picked up by the joiners (e.g. "python." at sentence end)
    tokens = [t.rstrip("./-") for t in tokens]
    return [t for t in tokens if t and t not in ENGLISH_STOP_WORDS]


def looks_non_english(text: str, threshold: float = 0.5) -> bool:
    """Cheap heuristic for the boundary-case check: mostly non-ASCII letters."""
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return False
    ascii_share = sum(ch.isascii() for ch in letters) / len(letters)
    return ascii_share < threshold
