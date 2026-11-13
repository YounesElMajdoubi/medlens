"""Europe PMC client — free REST API, no key required.

* `search()` returns abstracts + rich metadata (cursor-based pagination).
* `fetch_fulltext()` downloads open-access JATS XML and keeps the section structure.

Docs: https://europepmc.org/RestfulWebService
"""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from typing import Any

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from medlens.schemas import Document, Section
from medlens.textutils import clean_text

log = logging.getLogger(__name__)

BASE_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest"
_SKIP_SECTIONS = ("reference", "acknowledg", "funding", "conflict", "competing", "author contrib", "supplementary", "abbreviation", "data availability")


class EuropePMCClient:
    def __init__(self, timeout: float = 30.0, client: httpx.Client | None = None) -> None:
        self._client = client or httpx.Client(
            timeout=timeout, headers={"User-Agent": "medlens-rag/0.1 (research prototype)"}
        )

    @retry(
        retry=retry_if_exception_type((httpx.TransportError, httpx.HTTPStatusError)),
        wait=wait_exponential(multiplier=1, max=20),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    def _get(self, path: str, params: dict[str, Any] | None = None) -> httpx.Response:
        resp = self._client.get(f"{BASE_URL}/{path}", params=params)
        resp.raise_for_status()
        return resp

    def search(
        self,
        query: str,
        max_results: int = 100,
        open_access_only: bool = False,
        min_year: int | None = None,
    ) -> Iterator[Document]:
        q = query
        if open_access_only:
            q += " AND OPEN_ACCESS:y"
        if min_year:
            q += f" AND PUB_YEAR:[{min_year} TO 3000]"
        q += " AND HAS_ABSTRACT:y"
        cursor, seen = "*", 0
        while seen < max_results:
            page = min(100, max_results - seen)
            data = self._get(
                "search",
                {"query": q, "format": "json", "resultType": "core", "pageSize": page, "cursorMark": cursor},
            ).json()
            results = data.get("resultList", {}).get("result", [])
            if not results:
                break
            for rec in results:
                doc = parse_search_record(rec)
                if doc is not None:
                    seen += 1
                    yield doc
                    if seen >= max_results:
                        break
            next_cursor = data.get("nextCursorMark")
            if not next_cursor or next_cursor == cursor:
                break
            cursor = next_cursor

    def fetch_fulltext(self, pmcid: str) -> list[Section]:
        try:
            xml = self._get(f"{pmcid}/fullTextXML").text
        except httpx.HTTPError as exc:  # not every OA record has XML
            log.debug("No full text for %s: %s", pmcid, exc)
            return []
        return parse_jats_sections(xml)

    def search_with_fulltext(self, query: str, max_results: int = 50, **kw: Any) -> Iterator[Document]:
        for doc in self.search(query, max_results=max_results, open_access_only=True, **kw):
            pmcid = doc.metadata.get("pmcid")
            if pmcid:
                body = self.fetch_fulltext(pmcid)
                if body:
                    doc.sections.extend(body)
            yield doc


def parse_search_record(rec: dict[str, Any]) -> Document | None:
    abstract = clean_text(rec.get("abstractText", ""))
    if not abstract:
        return None
    pmid, pmcid = rec.get("pmid"), rec.get("pmcid")
    if pmid:
        doc_id, url = f"PMID:{pmid}", f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
    elif pmcid:
        doc_id, url = f"PMC:{pmcid}", f"https://europepmc.org/article/PMC/{pmcid}"
    else:
        doc_id = f"{rec.get('source', 'EPMC')}:{rec.get('id')}"
        url = f"https://europepmc.org/article/{rec.get('source')}/{rec.get('id')}"
    year = rec.get("pubYear")
    journal = (rec.get("journalInfo") or {}).get("journal", {}).get("title")
    return Document(
        doc_id=doc_id,
        title=clean_text(rec.get("title", "")),
        sections=[Section(title="Abstract", text=abstract)],
        source="europepmc",
        url=url,
        year=int(year) if str(year).isdigit() else None,
        journal=journal,
        authors=rec.get("authorString"),
        metadata={
            "pmcid": pmcid,
            "doi": rec.get("doi"),
            "is_open_access": rec.get("isOpenAccess") == "Y",
            "pub_type": (rec.get("pubTypeList") or {}).get("pubType", []),
            "cited_by": rec.get("citedByCount"),
        },
    )


def parse_jats_sections(xml: str) -> list[Section]:
    """Extract top-level <sec> blocks of a JATS body, skipping boilerplate sections."""
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return []
    body = root.find(".//body")
    if body is None:
        return []
    sections: list[Section] = []
    for sec in body.findall("./sec"):
        title_el = sec.find("title")
        title = clean_text("".join(title_el.itertext())) if title_el is not None else ""
        if any(s in title.lower() for s in _SKIP_SECTIONS):
            continue
        paragraphs = [clean_text("".join(p.itertext())) for p in sec.iter("p")]
        text = " ".join(p for p in paragraphs if p)
        if text:
            sections.append(Section(title=title or "Body", text=text))
    return sections
