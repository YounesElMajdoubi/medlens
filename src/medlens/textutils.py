"""Small, dependency-free text utilities (tokenisation, sentence splitting, cleaning)."""

from __future__ import annotations

import html
import re
import unicodedata

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
# Split after . ! ? when followed by whitespace + capital/digit/opening bracket.
# Avoid splitting on common biomedical abbreviations ("et al.", "vs.", "e.g.", "Fig.").
_ABBREV = (
    r"(?<!\bet al\.)(?<!\bvs\.)(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bFig\.)(?<!\bapprox\.)(?<!\bNo\.)"
)
_SENT_RE = re.compile(_ABBREV + r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")

STOPWORDS = frozenset(
    """a an and are as at be been but by can could did do does for from had has have how
    if in into is it its may might of on or our such than that the their them then there
    these they this those to was we were what when where which while who whom why will with
    would after before between during under over among also not no
    le la les un une des du de et ou en dans sur pour par avec est sont que qui quoi quel
    quelle quels quelles au aux ce cet cette ces il elle ils elles on nous vous leur leurs
    se sa son ses pas plus ne y d l""".split()
)


def clean_text(text: str) -> str:
    text = html.unescape(_TAG_RE.sub(" ", text or ""))
    text = unicodedata.normalize("NFKC", text)
    return _WS_RE.sub(" ", text).strip()


def strip_accents(text: str) -> str:
    text = text.replace("œ", "oe").replace("æ", "ae").replace("Œ", "OE").replace("Æ", "AE")
    return "".join(
        c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn"
    )


def tokenize(text: str) -> list[str]:
    """Lower-case, accent-folded word tokens without stop-words, with light suffix stemming."""
    tokens = _TOKEN_RE.findall(strip_accents(text.lower()))
    return [_stem(t) for t in tokens if t not in STOPWORDS and len(t) > 1]


def _stem(tok: str) -> str:
    # Deliberately conservative plural/suffix folding: robust for biomedical terms.
    if len(tok) > 5 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 4 and tok.endswith("es") and not tok.endswith(("ses", "ves")):
        return tok[:-1]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
        return tok[:-1]
    return tok


def split_sentences(text: str) -> list[str]:
    text = clean_text(text)
    if not text:
        return []
    return [s.strip() for s in _SENT_RE.split(text) if s.strip()]


_FR_MARKERS = frozenset("le la les des du est sont une dans pour avec quel quelle quels quelles est-ce chez".split())
_EN_MARKERS = frozenset("the is are of in for with what which does do how and".split())


def guess_language(text: str) -> str:
    """Cheap FR/EN guess used when LLM query analysis is disabled."""
    words = re.findall(r"[a-zà-ÿ'-]+", text.lower())
    fr = sum(w in _FR_MARKERS for w in words) + 2 * bool(re.search(r"[éèêàùç]", text.lower()))
    en = sum(w in _EN_MARKERS for w in words)
    return "fr" if fr > en else "en"


def word_count(text: str) -> int:
    return len(text.split())
