"""Streamlit chat UI consuming the SSE API.

    streamlit run src/medlens/ui/app.py
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from typing import Any

import httpx
import streamlit as st

NODE_LABELS = {
    "analyze": "🧭 Analyse de la question",
    "retrieve": "🔎 Recherche hybride (BM25 + dense + HyDE)",
    "rerank": "📊 Reranking cross-encoder",
    "grade": "⚖️ Évaluation de la pertinence des preuves",
    "refine": "🔁 Recherche corrective",
    "generate": "✍️ Rédaction de la réponse citée",
    "verify": "✅ Vérification des affirmations",
    "direct_reply": "💬 Réponse directe",
    "decide": "🧪 Décision",
}

st.set_page_config(page_title="MedLens", page_icon="🔬", layout="wide")


def sse_events(url: str, payload: dict[str, Any], token: str | None) -> Iterator[dict[str, Any]]:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    with httpx.stream("POST", url, json=payload, headers=headers, timeout=180) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if line.startswith("data: "):
                yield json.loads(line[6:])


def render_sources(answer: dict[str, Any]) -> None:
    if not answer.get("citations"):
        return
    with st.expander(f"📚 Sources ({len(answer['citations'])})", expanded=False):
        for c in answer["citations"]:
            title = c["title"] or c["doc_id"]
            link = f"[{title}]({c['url']})" if c.get("url") else title
            year = f"({c['year']})" if c.get("year") else ""
            st.markdown(f"**[{c['index']}]** {link} {year}")
            st.caption(c["snippet"] + "…")


def render_metrics(answer: dict[str, Any]) -> None:
    u = answer["usage"]
    cols = st.columns(5)
    cols[0].metric("Latence", f"{answer['latency_ms'] / 1000:.1f} s")
    cols[1].metric("Appels LLM", u["calls"])
    cols[2].metric("Coût", f"${u['cost_usd']:.4f}")
    cov = answer.get("citation_coverage")
    cols[3].metric("Phrases citées", f"{cov * 100:.0f} %" if cov is not None else "—")
    g = answer.get("grounded")
    cols[4].metric("Vérification", "✅ fondée" if g else ("⚠️ partielle" if g is False else "—"))
    if answer.get("unsupported_claims"):
        st.warning("Affirmations non étayées par les sources :\n\n" + "\n".join(f"- {c}" for c in answer["unsupported_claims"]))


# ------------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🔬 MedLens")
    st.caption("RAG agentique sur la littérature biomédicale — réponses sourcées et vérifiées.")
    api_url = st.text_input("API", os.getenv("MEDLENS_API_URL", "http://localhost:8000"))
    token = os.getenv("MEDLENS_API_TOKEN") or None
    st.subheader("Options")
    retrieval_mode = st.selectbox("Retrieval", ["hybrid", "dense", "bm25"])
    query_analysis = st.toggle("Analyse/réécriture de requête + HyDE", True)
    rerank = st.toggle("Reranking cross-encoder", True)
    corrective = st.toggle("Boucle corrective (grading)", True)
    live = st.toggle("Recherche live Europe PMC", True)
    verify = st.toggle("Vérification des affirmations", True)
    if st.button("🗑️ Nouvelle conversation"):
        st.session_state.messages = []
    try:
        h = httpx.get(f"{api_url}/health", timeout=3).json()
        st.success(f"API OK · {h['n_chunks']:,} chunks · {h['llm']}")
    except Exception:
        st.error("API injoignable — lancez `medlens serve`.")

st.session_state.setdefault("messages", [])

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("answer"):
            render_sources(m["answer"])

if not st.session_state.messages:
    st.markdown("#### Posez une question clinique ou de recherche, en français ou en anglais.")
    st.caption("Ex. : *Le faricimab permet-il d'espacer les injections dans l'œdème maculaire diabétique ?*")

if question := st.chat_input("Votre question…"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages[:-1]]
    payload = {"question": question, "history": history[-8:], "options": {
        "retrieval_mode": retrieval_mode, "query_analysis": query_analysis, "hyde": query_analysis,
        "rerank": rerank, "corrective": corrective, "live_search": live, "verify": verify}}

    with st.chat_message("assistant"):
        status = st.status("Recherche des preuves…", expanded=False)
        placeholder = st.empty()
        text, answer = "", None
        try:
            for ev in sse_events(f"{api_url}/ask/stream", payload, token):
                if ev["type"] == "step":
                    status.write(f"{NODE_LABELS.get(ev['node'], ev['node'])} — {ev['duration_ms']:.0f} ms")
                    if ev["node"] == "refine":
                        status.caption(f"↳ requête : *{ev['detail'].get('follow_up_query', '')}* · "
                                       f"{ev['detail'].get('n_live', 0)} passages live")
                elif ev["type"] == "token":
                    text += ev["text"]
                    placeholder.markdown(text + "▌")
                elif ev["type"] == "replace":
                    text = ev["text"]
                    status.write("↻ Réponse révisée après vérification")
                elif ev["type"] == "answer":
                    answer = ev["answer"]
                elif ev["type"] == "error":
                    st.error(ev["message"])
            status.update(label="Terminé", state="complete")
        except httpx.HTTPError as exc:
            status.update(label="Erreur", state="error")
            st.error(f"Erreur API : {exc}")
        if answer:
            placeholder.markdown(answer["answer"])
            render_sources(answer)
            render_metrics(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer["answer"], "answer": answer})
