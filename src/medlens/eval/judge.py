"""LLM-as-a-judge faithfulness (claim-level, RAGAS-style) with an independent judge prompt."""

from __future__ import annotations

from collections.abc import Sequence

from medlens.llm.client import LLMClient, parse_json
from medlens.llm.prompts import verify_messages
from medlens.schemas import ScoredChunk, Usage


def faithfulness(
    llm: LLMClient, answer: str, contexts: Sequence[ScoredChunk], model: str | None = None,
    usage: Usage | None = None,
) -> float | None:
    """Share of atomic claims in `answer` that are entailed by `contexts` (None if no claims)."""
    if not answer.strip() or not contexts:
        return None
    data = parse_json(llm.complete(verify_messages(answer, contexts), json_mode=True, model=model,
                                   usage=usage, tag="judge"))
    claims = [c for c in data.get("claims", []) if isinstance(c, dict)]
    if not claims:
        return None
    return sum(bool(c.get("supported")) for c in claims) / len(claims)
