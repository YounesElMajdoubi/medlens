"""PubMedQA (Jin et al., EMNLP 2019) as a retrieval + QA benchmark.

* `pqa_labeled` (1,000 expert-annotated questions) gives questions, a gold abstract (PMID) and a
  yes / no / maybe label.
* `pqa_artificial` abstracts are added as *distractors* so retrieval is non-trivial.

Leakage note: PubMedQA questions are derived from article titles, so titles are deliberately
NOT indexed, and the gold "conclusion" (long_answer) is never part of the corpus.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from medlens.schemas import Document, Section

HF_DATASET = "qiaojin/PubMedQA"


class QAExample(BaseModel):
    qid: str
    question: str
    gold_doc_id: str
    decision: str  # yes | no | maybe
    long_answer: str
    gold_context: str


def _record_to_document(rec: dict[str, Any], source: str) -> Document:
    ctx = rec["context"]
    labels = ctx.get("labels") or [""] * len(ctx["contexts"])
    sections = [
        Section(title=(lab or "").title(), text=txt) for txt, lab in zip(ctx["contexts"], labels)
    ]
    pmid = str(rec["pubid"])
    return Document(
        doc_id=f"PMID:{pmid}",
        title="",  # see leakage note
        sections=sections,
        source=source,
        url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        metadata={"meshes": ctx.get("meshes", [])},
    )


def load_pubmedqa(n_distractors: int = 5000, seed: int = 0) -> tuple[list[Document], list[QAExample]]:
    from datasets import load_dataset  # optional dependency ([eval] extra)

    labeled = load_dataset(HF_DATASET, "pqa_labeled", split="train")
    docs: list[Document] = []
    examples: list[QAExample] = []
    gold_ids: set[str] = set()
    for rec in labeled:
        doc = _record_to_document(rec, "pubmedqa-labeled")
        docs.append(doc)
        gold_ids.add(doc.doc_id)
        examples.append(
            QAExample(
                qid=str(rec["pubid"]),
                question=rec["question"],
                gold_doc_id=doc.doc_id,
                decision=rec["final_decision"],
                long_answer=rec["long_answer"],
                gold_context=doc.text,
            )
        )
    if n_distractors > 0:
        artificial = load_dataset(HF_DATASET, "pqa_artificial", split="train", streaming=True)
        artificial = artificial.shuffle(seed=seed, buffer_size=10_000)
        for rec in artificial:
            doc = _record_to_document(rec, "pubmedqa-artificial")
            if doc.doc_id in gold_ids:
                continue
            docs.append(doc)
            if len(docs) - len(examples) >= n_distractors:
                break
    return docs, examples


def save_jsonl(items: list[BaseModel], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for it in items:
            fh.write(it.model_dump_json() + "\n")


def read_documents(path: Path) -> Iterator[Document]:
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield Document.model_validate(json.loads(line))


def read_examples(path: Path) -> list[QAExample]:
    with path.open(encoding="utf-8") as fh:
        return [QAExample.model_validate(json.loads(line)) for line in fh if line.strip()]
