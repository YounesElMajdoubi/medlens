"""All prompts in one place (versioned with the code, easy to diff and ablate)."""

from __future__ import annotations

from collections.abc import Sequence

from medlens.schemas import ScoredChunk

PROMPT_VERSION = "2026-11-v3"

LANG_NAMES = {"fr": "French", "en": "English", "es": "Spanish", "ar": "Arabic", "de": "German", "it": "Italian"}


def format_passages(items: Sequence[ScoredChunk], max_words: int = 750) -> str:
    blocks = []
    for i, it in enumerate(items, start=1):
        c = it.chunk
        words = c.text.split()
        text = " ".join(words[:max_words]) + (" …" if len(words) > max_words else "")
        meta = ", ".join(str(x) for x in (c.journal, c.year) if x)
        head = f"[{i}] {c.title}" + (f" ({meta})" if meta else "")
        if c.section:
            head += f" — {c.section}"
        blocks.append(f"{head}\n{text}")
    return "\n\n".join(blocks)


def _history_block(history: Sequence[dict[str, str]]) -> str:
    if not history:
        return "(none)"
    return "\n".join(f"{m['role'].upper()}: {m['content'][:600]}" for m in history[-6:])


# ---------------------------------------------------------------------- query analysis
ANALYZE_SYSTEM = """You are the query-planning module of a biomedical literature search engine.
The index contains English-language PubMed/Europe PMC abstracts and articles.
Return ONLY a JSON object with these keys:
- "standalone_question": the user's latest question rewritten to be self-contained (resolve pronouns using the conversation), in the user's language.
- "language": ISO 639-1 code of the user's language.
- "english_question": the standalone question translated into natural ENGLISH (identical if already English).
- "needs_retrieval": false only for greetings, chit-chat or questions about yourself; true otherwise.
- "search_queries": 1 to 3 short ENGLISH search queries (keywords, MeSH-style synonyms, expand abbreviations) covering distinct facets of the question.
- "hypothetical_abstract": 2-3 sentences in ENGLISH written as if they came from an abstract that answers the question (used for HyDE dense retrieval; plausibility matters, not truth)."""


def analyze_messages(question: str, history: Sequence[dict[str, str]]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": ANALYZE_SYSTEM},
        {"role": "user", "content": f"Conversation so far:\n{_history_block(history)}\n\nLatest question: {question}\n\nReturn the JSON."},
    ]


# ---------------------------------------------------------------------------- grading
GRADE_SYSTEM = """You are a strict evidence grader for a biomedical question-answering system.
Given a question and numbered passages, decide which passages contain information that helps answer it.
Return ONLY a JSON object:
{"relevant": [passage numbers], "sufficient": true|false, "missing_information": "what is still needed, or empty", "follow_up_query": "a short ENGLISH search query to find the missing evidence, or empty"}
"sufficient" is true only if the relevant passages together allow a well-supported answer."""


def grade_messages(question: str, items: Sequence[ScoredChunk]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": GRADE_SYSTEM},
        {"role": "user", "content": f"Question: {question}\n\nPassages:\n{format_passages(items, 350)}\n\nReturn the JSON."},
    ]


# ------------------------------------------------------------------------- generation
ANSWER_SYSTEM = """You are MedLens, an evidence-based assistant for clinicians and researchers.
Rules:
1. Use ONLY the numbered passages below. Do not use outside knowledge for factual claims.
2. Cite every factual sentence with the supporting passage number(s) in square brackets, e.g. "... reduced central macular thickness [2][4]." Never cite a number that does not exist.
3. If the passages are insufficient or conflicting, say so explicitly and explain what is missing.
4. Be precise about the evidence: mention study design, population and size when available, and avoid overstating causality.
5. Start with a 1-2 sentence direct answer, then the supporting details. Use concise Markdown.
6. Write the answer in {language}. Keep medical terms accurate.
This is a research aid, not a substitute for clinical judgment."""


def answer_messages(question: str, items: Sequence[ScoredChunk], language: str, history: Sequence[dict[str, str]] = ()) -> list[dict[str, str]]:
    lang = LANG_NAMES.get(language, language or "English")
    msgs = [{"role": "system", "content": ANSWER_SYSTEM.format(language=lang)}]
    msgs += [{"role": m["role"], "content": m["content"]} for m in list(history)[-4:]]
    msgs.append({"role": "user", "content": f"Passages:\n{format_passages(items)}\n\nQuestion: {question}"})
    return msgs


DIRECT_SYSTEM = "You are MedLens, a biomedical literature assistant. Reply briefly and politely in {language}. If the user asks a medical question, invite them to ask it precisely so you can search the literature."


_DECISION_RULES = """Label the question the way the study's own authors would conclude it:
- "yes": the main findings support the statement in the question, even if the study has limitations, is observational, or the effect is moderate.
- "no": the main findings contradict it, OR show no significant effect / no significant difference / no association.
- "maybe": ONLY when the results themselves are genuinely split or the authors explicitly state that no conclusion can be drawn.
Do not choose "maybe" merely because of study-design limitations, small samples, subgroup effects or the need for further research — commit to the direction of the main result."""

DECISION_SYSTEM = """You answer biomedical research questions with yes, no or maybe, based ONLY on the numbered passages.
""" + _DECISION_RULES + """
Return ONLY a JSON object: {"reasoning": "2-4 sentences citing passages like [1]", "decision": "yes"|"no"|"maybe"}"""

CLOSED_BOOK_SYSTEM = """You answer biomedical research questions with yes, no or maybe from your own knowledge of the literature.
""" + _DECISION_RULES + """
Return ONLY a JSON object: {"reasoning": "2-4 sentences", "decision": "yes"|"no"|"maybe"}"""


def decision_messages(question: str, items: Sequence[ScoredChunk]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": DECISION_SYSTEM},
        {"role": "user", "content": f"Passages:\n{format_passages(items)}\n\nQuestion: {question}\n\nReturn the JSON."},
    ]


def closed_book_messages(question: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": CLOSED_BOOK_SYSTEM},
        {"role": "user", "content": f"Question: {question}\n\nReturn the JSON."},
    ]


# ------------------------------------------------------------------------ verification
VERIFY_SYSTEM = """You are a fact-checking module. Split the ANSWER into atomic factual claims and check each one strictly against the numbered PASSAGES.
A claim is supported only if the passages state or directly entail it. Statements that the evidence is insufficient count as supported.
Return ONLY a JSON object: {"claims": [{"claim": "...", "supported": true|false, "passages": [numbers]}]}"""


def verify_messages(answer: str, items: Sequence[ScoredChunk]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": VERIFY_SYSTEM},
        {"role": "user", "content": f"PASSAGES:\n{format_passages(items)}\n\nANSWER:\n{answer}\n\nReturn the JSON."},
    ]


REVISE_INSTRUCTION = """Your previous answer contained claims not supported by the passages:
{claims}
Rewrite the answer so that every claim is supported by a cited passage; remove or qualify the unsupported ones. Same language, same citation format."""
