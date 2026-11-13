# Résultats MedLens

Généré automatiquement par `medlens eval` — ne pas éditer à la main.

| Paramètre | Valeur |
|---|---|
| date | `2026-11-13 02:05 UTC` |
| llm | `deepseek-v4-flash` |
| embedder | `intfloat/multilingual-e5-small` |
| reranker | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` |
| n_questions | `300` |
| seed | `42` |
| prompt_version | `2026-11-v3` |
| chunk_size/overlap | `180/40` |

## Retrieval

**Retrieval — PubMedQA, n = 1000 questions** (moyenne [IC 95 % bootstrap], en %)

| Configuration | Recall@1 | Recall@5 | Recall@10 | MRR@10 | Ndcg@10 | Latence p50 (ms) |
|---|---|---|---|---|---|---|
| BM25 | 89.6 [87.7–91.4] | 96.1 [94.8–97.2] | 96.8 [95.7–97.9] | 92.3 [90.8–93.7] | 93.4 [92.1–94.7] | 1 |
| Dense | 92.9 [91.3–94.4] | 98.3 [97.4–99.0] | 98.8 [98.0–99.4] | 95.3 [94.2–96.4] | 96.2 [95.2–97.1] | 140 |
| Hybrid (RRF) | 92.7 [91.0–94.3] | 98.2 [97.3–98.9] | 99.1 [98.5–99.6] | 95.1 [93.8–96.1] | 96.1 [95.1–97.0] | 128 |
| Hybrid + rerank | 92.7 [91.1–94.3] | 97.7 [96.7–98.6] | 98.8 [98.1–99.4] | 95.0 [93.9–96.2] | 96.0 [95.0–96.9] | 3693 |
| Hybrid + rerank + LLM query/HyDE | 93.2 [91.7–94.7] | 98.0 [97.1–98.8] | 99.1 [98.5–99.6] | 95.3 [94.3–96.4] | 96.3 [95.4–97.2] | 15784 |

![retrieval](retrieval.png)

## Question-answering

**Question-answering — PubMedQA (yes/no/maybe), n = 300** (distribution gold : {'yes': 161, 'no': 100, 'maybe': 39})

| Système | Accuracy % | Macro-F1 % | Evidence recall % | Fidélité (LLM-judge) % | Appels LLM / q | Coût / 1000 q (USD) | Latence p50 (s) |
|---|---|---|---|---|---|---|---|
| LLM seul (closed-book) | 54.7 [49.0–60.3] | 40.7 [35.7–46.0] | — | — | 1.0 | 0.00 | 0.0 |
| RAG naïf (BM25+dense, sans agent) | 74.7 [69.7–79.7] | 55.2 [51.6–59.5] | 99.3 [98.3–100.0] | 84.0 [79.6–87.8] | 1.0 | 0.19 | 1.7 |
| MedLens (agentique, correctif) | 78.7 [74.0–83.3] | 65.7 [59.1–71.9] | 99.3 [98.3–100.0] | 85.6 [82.2–88.8] | 3.25 | 0.35 | 33.1 |
| Oracle (abstract gold fourni) | 79.0 [74.3–83.7] | 66.9 [60.0–73.2] | — | — | 1.0 | 0.02 | 0.0 |

**Tests de McNemar exacts (appariés)**

| Comparaison | A juste / B faux | B juste / A faux | p |
|---|---|---|---|
| medlens vs closed_book | 88 | 16 | 3.18e-13 |
| medlens vs naive_rag | 21 | 9 | 0.0428 |
| naive_rag vs closed_book | 78 | 18 | 4.45e-10 |
| oracle vs medlens | 7 | 6 | 1 |

![qa](qa_accuracy.png)
