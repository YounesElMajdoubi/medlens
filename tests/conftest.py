from __future__ import annotations

import json
from pathlib import Path

import pytest

from medlens.config import Settings
from medlens.indexing.embeddings import HashingEmbedder
from medlens.indexing.index import KnowledgeBase
from medlens.llm.client import FakeLLM
from medlens.pipeline.graph import RAGPipeline
from medlens.retrieval.hybrid import HybridRetriever
from medlens.schemas import Document, Section

CORPUS = [
    ("PMID:1", "Faricimab for diabetic macular edema",
     "Faricimab, a bispecific antibody against VEGF-A and angiopoietin-2, was non-inferior to aflibercept for visual acuity gains in diabetic macular edema. "
     "In the YOSEMITE and RHINE trials, more than half of patients reached dosing intervals of 16 weeks."),
    ("PMID:2", "Intraocular pressure lowering in open-angle glaucoma",
     "Lowering intraocular pressure reduces the risk of visual field progression in open-angle glaucoma. "
     "Prostaglandin analogues are commonly used as first-line topical therapy."),
    ("PMID:3", "Smartphone visual acuity testing in children",
     "Smartphone-based visual acuity tests showed good agreement with standard ETDRS charts in school children. "
     "Such tools may support amblyopia screening in low-resource settings."),
    ("PMID:4", "Central serous chorioretinopathy after corticosteroids",
     "Central serous chorioretinopathy has been reported after intravitreal dexamethasone implants. "
     "Corticosteroid exposure is a well-known risk factor for the disease."),
]


def make_docs() -> list[Document]:
    return [Document(doc_id=i, title=t, sections=[Section(title="Abstract", text=x)],
                     url=f"https://pubmed.ncbi.nlm.nih.gov/{i[5:]}/", year=2022) for i, t, x in CORPUS]


def default_handler(tag: str, messages: list[dict[str, str]], json_mode: bool) -> str:
    if tag == "analyze":
        return json.dumps({
            "standalone_question": "Does faricimab allow longer dosing intervals in diabetic macular edema?",
            "language": "en",
            "english_question": "Does faricimab allow longer dosing intervals in diabetic macular edema?",
            "needs_retrieval": True,
            "search_queries": ["faricimab diabetic macular edema dosing interval"],
            "hypothetical_abstract": "Faricimab extended dosing intervals to 16 weeks in DME.",
        })
    if tag == "grade":
        return json.dumps({"relevant": [1], "sufficient": True, "missing_information": "", "follow_up_query": ""})
    if tag in ("verify", "judge"):
        return json.dumps({"claims": [{"claim": "Faricimab extends intervals", "supported": True, "passages": [1]}]})
    if tag == "decide":
        return json.dumps({"reasoning": "Passage [1] reports 16-week intervals.", "decision": "yes"})
    return "Yes. Over half of patients reached 16-week dosing intervals with faricimab [1]."


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(_env_file=None, data_dir=tmp_path, vector_backend="numpy", embedding_backend="hashing",
                    reranker_backend="none", enable_live_search=False, llm_cache=False,
                    chunk_size_words=60, chunk_overlap_words=10)


@pytest.fixture
def kb(settings: Settings) -> KnowledgeBase:
    return KnowledgeBase.build(make_docs(), settings, HashingEmbedder())


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM(default_handler)


@pytest.fixture
def pipeline(settings: Settings, kb: KnowledgeBase, fake_llm: FakeLLM) -> RAGPipeline:
    return RAGPipeline(settings, fake_llm, HybridRetriever(kb))
