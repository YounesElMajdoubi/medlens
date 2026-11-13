"""Section-aware, sentence-preserving chunking with overlap.

Chunks never cross section boundaries (Methods / Results text is not mixed) and never cut a
sentence in half. Each chunk carries its document title and section name, which are prepended
as a *contextual header* at indexing time — a cheap trick that measurably helps both BM25 and
dense retrieval on short scientific passages.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

from medlens.schemas import Chunk, Document
from medlens.textutils import split_sentences, word_count


def chunk_document(doc: Document, size_words: int = 180, overlap_words: int = 40) -> list[Chunk]:
    if overlap_words >= size_words:
        raise ValueError("overlap_words must be smaller than size_words")
    chunks: list[Chunk] = []
    position = 0
    for section in doc.sections:
        for text in _pack_sentences(split_sentences(section.text), size_words, overlap_words):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}#{position}",
                    doc_id=doc.doc_id,
                    text=text,
                    title=doc.title,
                    section=section.title,
                    position=position,
                    url=doc.url,
                    year=doc.year,
                    journal=doc.journal,
                )
            )
            position += 1
    return chunks


def chunk_documents(
    docs: Iterable[Document], size_words: int = 180, overlap_words: int = 40
) -> Iterator[Chunk]:
    for doc in docs:
        yield from chunk_document(doc, size_words, overlap_words)


def _pack_sentences(sentences: list[str], size: int, overlap: int) -> Iterator[str]:
    window: list[str] = []
    window_len = 0
    for sent in sentences:
        n = word_count(sent)
        if window and window_len + n > size:
            yield " ".join(window)
            # carry over trailing sentences up to `overlap` words
            carry: list[str] = []
            carry_len = 0
            for prev in reversed(window):
                pl = word_count(prev)
                if carry_len + pl > overlap:
                    break
                carry.insert(0, prev)
                carry_len += pl
            window, window_len = carry, carry_len
        if n > size:  # pathological very long sentence: hard-split on words
            words = sent.split()
            for i in range(0, len(words), size - overlap):
                yield " ".join(words[i : i + size])
            window, window_len = [], 0
            continue
        window.append(sent)
        window_len += n
    if window:
        yield " ".join(window)
