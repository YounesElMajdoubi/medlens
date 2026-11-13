"""Deterministic citation post-processing: validation, renumbering and coverage."""

from __future__ import annotations

import re
from collections.abc import Sequence

from medlens.schemas import Citation, ScoredChunk
from medlens.textutils import split_sentences

_CITE_RE = re.compile(r"\[(\d+(?:\s*[,–-]\s*\d+)*)\]")


def _expand(group: str) -> list[int]:
    out: list[int] = []
    for part in re.split(r"\s*,\s*", group):
        if re.search(r"[–-]", part):
            a, b = (int(x) for x in re.split(r"\s*[–-]\s*", part))
            out.extend(range(min(a, b), max(a, b) + 1))
        else:
            out.append(int(part))
    return out


def cited_indices(text: str) -> list[int]:
    seen: list[int] = []
    for m in _CITE_RE.finditer(text):
        for i in _expand(m.group(1)):
            if i not in seen:
                seen.append(i)
    return seen


def finalize_citations(answer: str, contexts: Sequence[ScoredChunk]) -> tuple[str, list[Citation], int]:
    """Drop citations to non-existent passages and renumber the valid ones 1..k in order of
    first appearance. Returns (clean_answer, citations, n_invalid)."""
    n = len(contexts)
    order = [i for i in cited_indices(answer) if 1 <= i <= n]
    mapping = {old: new for new, old in enumerate(order, start=1)}
    invalid = 0

    def repl(m: re.Match[str]) -> str:
        nonlocal invalid
        kept = []
        for i in _expand(m.group(1)):
            if i in mapping:
                kept.append(mapping[i])
            else:
                invalid += 1
        return "".join(f"[{k}]" for k in dict.fromkeys(kept))

    clean = _CITE_RE.sub(repl, answer)
    clean = re.sub(r"\s+([.,;:])", r"\1", clean)
    citations = []
    for old, new in mapping.items():
        c = contexts[old - 1].chunk
        citations.append(
            Citation(index=new, chunk_id=c.chunk_id, doc_id=c.doc_id, title=c.title or c.doc_id,
                     url=c.url, year=c.year, snippet=" ".join(c.text.split()[:60]))
        )
    return clean, citations, invalid


def citation_coverage(answer: str, min_words: int = 6) -> float | None:
    """Share of substantive sentences carrying at least one [n] citation."""
    lines = [ln for ln in answer.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    sentences = [s for ln in lines for s in split_sentences(ln) if len(s.split()) >= min_words]
    if not sentences:
        return None
    return sum(bool(_CITE_RE.search(s)) for s in sentences) / len(sentences)
