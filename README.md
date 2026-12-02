# 🔬 MedLens — RAG agentique et auto-correctif sur la littérature biomédicale

[![CI](https://github.com/YounesElMajdoubi/medlens/actions/workflows/ci.yml/badge.svg)](https://github.com/YounesElMajdoubi/medlens/actions)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

> Posez une question clinique en français ou en anglais : MedLens cherche dans PubMed / Europe PMC, évalue lui‑même la qualité des preuves, relance une recherche si elles sont insuffisantes, puis rédige une réponse **dont chaque phrase est citée et vérifiée**.

<!-- Enregistrer une démo (Streamlit) et la placer ici : docs/demo.gif -->

---

## Pourquoi ce projet

Les LLM généralistes hallucinent des références et ne disent pas d'où vient l'information — inacceptable en médecine. MedLens applique au RAG les exigences de la médecine fondée sur les preuves : **sources traçables, niveau de preuve explicite, et évaluation chiffrée avec intervalles de confiance** plutôt que des démos choisies.

## Ce qui le distingue d'un RAG « tutoriel »

| Brique | Implémentation | Pourquoi |
|---|---|---|
| **Recherche hybride** | BM25 *implémenté from scratch* (index inversé NumPy) + embeddings denses multilingues (E5) dans **Qdrant**, fusionnés par **Reciprocal Rank Fusion** | Le lexical capte les termes rares (noms de molécules, gènes), le dense capte la sémantique ; RRF fusionne sans calibrer les scores |
| **Compréhension de la requête** | Réécriture en question autonome (multi‑tour), traduction FR→EN, décomposition en 1‑3 sous‑requêtes, **HyDE** | Une question en français retrouve des abstracts anglais ; les requêtes multiples augmentent le rappel |
| **Reranking** | Cross‑encoder multilingue sur 30 candidats + diversification (≤ 2 passages / article) | Précision du top‑k, évite qu'un seul article sature le contexte |
| **Boucle corrective (CRAG)** | Un LLM‑juge note la pertinence des passages ; si insuffisant → requête de relance, nouvelle recherche locale **et recherche live Europe PMC**, re‑ranking, re‑notation | L'agent sait dire « je n'ai pas assez de preuves » et va les chercher |
| **Génération ancrée** | Citations `[n]` obligatoires, validation et renumérotation déterministes, taux de phrases citées | Aucune référence inventée ne peut atteindre l'utilisateur |
| **Auto‑vérification** | Décomposition de la réponse en affirmations atomiques, vérification contre les sources, **révision automatique** si des affirmations ne sont pas étayées | Réduit les hallucinations résiduelles |
| **Évaluation rigoureuse** | PubMedQA (1 000 questions expertes + 10 000 distracteurs), ablations, **IC 95 % bootstrap**, **tests de McNemar appariés**, fidélité LLM‑juge, coût et latence p50/p95 | Mesurer, pas affirmer |
| **Production** | API FastAPI (JSON + **streaming SSE**), UI Streamlit, Docker Compose, auth Bearer, cache SQLite des réponses LLM, retries exponentiels, suivi des tokens/coûts | Déployable, reproductible, économique |
| **Qualité** | 28 tests (LLM factice + embedder par hachage → CI sans GPU ni clé API), ruff, GitHub Actions | |

## Architecture

```mermaid
flowchart LR
    Q([Question FR/EN<br/>+ historique]) --> A[Analyse<br/>réécriture · traduction<br/>sous-requêtes · HyDE]
    A -->|salutation| D[Réponse directe]
    A --> R[Recherche hybride<br/>BM25 ⊕ dense ⊕ HyDE<br/>fusion RRF]
    R --> RR[Reranking<br/>cross-encoder]
    RR --> G{Grading<br/>LLM-juge}
    G -->|insuffisant| F[Relance<br/>requête corrigée]
    F --> L[(Index local<br/>Qdrant + BM25)]
    F --> E[(Europe PMC<br/>recherche live)]
    L --> RR
    E --> RR
    G -->|suffisant| GEN[Génération<br/>citations n obligatoires]
    GEN --> V{Vérification<br/>affirmations}
    V -->|non étayées| REV[Révision]
    REV --> OUT
    V -->|OK| OUT([Réponse citée<br/>+ trace + coût])
```

Chaque nœud est chronométré et émis comme un **événement** : le même code alimente la CLI, l'évaluation batch et le streaming token par token vers l'interface (étapes de l'agent visibles en direct).

## Évaluation

**Protocole** (`src/medlens/eval/`) :

- **Corpus** : les 1 000 abstracts annotés de PubMedQA + 10 000 abstracts distracteurs (`pqa_artificial`).
- **Contrôle des fuites** : les questions PubMedQA dérivent des titres → les titres ne sont **pas** indexés ; la conclusion (réponse longue) n'est jamais dans le corpus ; la recherche live est désactivée pendant le benchmark.
- **Retrieval** : Recall@k, MRR@10, nDCG@10 (au niveau article), pour 5 configurations en ablation.
- **QA** (yes/no/maybe) : accuracy et macro‑F1 avec IC 95 % bootstrap, comparaisons appariées par **test de McNemar exact**, *evidence recall*, fidélité (LLM‑juge), appels LLM, coût et latence par question.
- **Systèmes comparés** : LLM seul (closed‑book) · RAG naïf · MedLens complet · Oracle (abstract gold fourni = borne supérieure).

Le rapport complet (graphiques inclus) est généré par `make eval` dans [`results/RESULTS.md`](results/RESULTS.md). LLM : `deepseek-v4-flash` (mode réflexion désactivé, température 0) · embeddings `multilingual-e5-small` · reranker `mmarco-mMiniLMv2-L12`.

### Question-answering — jeu de test, 300 questions (yes / no / maybe)

| Système | Accuracy % [IC 95 %] | Macro‑F1 % | Evidence recall % | Fidélité (LLM‑juge) % | Appels LLM / q | Coût / 1 000 q |
|---|---|---|---|---|---|---|
| LLM seul (closed‑book) | 54,7 [49,0–60,3] | 40,7 | — | — | 1 | ~0,05 $ |
| RAG naïf (hybride, sans agent) | 74,7 [69,7–79,7] | 55,2 | 99,3 | 84,0 | 1 | 0,19 $ |
| **MedLens (agentique, correctif)** | **78,7 [74,0–83,3]** | **65,7** | 99,3 | 85,6 | 3,25 | 0,35 $ |
| Oracle (abstract gold fourni) | 79,0 [74,3–83,7] | 66,9 | — | — | 1 | ~0,08 $ |

Tests de McNemar exacts (appariés) : MedLens vs LLM seul **p = 3·10⁻¹³** (88 vs 16 questions discordantes) · MedLens vs RAG naïf **p = 0,043** (21 vs 9) · MedLens vs oracle p = 1.

**Lecture** : MedLens rattrape l'oracle (qui reçoit directement l'abstract gold) sans le connaître. Le gain sur le RAG naïf est surtout visible en macro‑F1 (+10,5 pts) : les étapes agentiques améliorent les classes minoritaires (*no*, *maybe*). Ce dernier écart reste modeste : avec 4 comparaisons, il ne survit pas à une correction de Bonferroni (seuil 0,0125).

### Retrieval — 1 000 questions, 11 000 abstracts (dont 10 000 distracteurs)

| Configuration | Recall@1 % | Recall@5 % | MRR@10 % | Latence p50 |
|---|---|---|---|---|
| BM25 (implémenté from scratch) | 89,6 [87,7–91,4] | 96,1 | 92,3 | 1 ms |
| Dense (E5 multilingue) | 92,9 [91,3–94,4] | 98,3 | 95,3 | 140 ms |
| Hybride (RRF) | 92,7 [91,0–94,3] | 98,2 | 95,1 | 128 ms |
| Hybride + reranking | 92,7 [91,1–94,3] | 97,7 | 95,0 | 3,7 s |
| Hybride + reranking + requêtes LLM / HyDE | 93,2 [91,7–94,7] | 98,0 | 95,3 | 15,8 s |

**Lecture** : le dense bat nettement BM25. Au‑delà, le benchmark est saturé (Recall@10 ≈ 99 %) : reranking et HyDE n'apportent pas de gain significatif, pour 25 à 100× plus de latence. Ils ne se justifient que sur des corpus plus difficiles.

### Journal de diagnostic (extrait)

1. **Biais « maybe »** — Tous les systèmes, oracle compris (56,7 %), étaient sous la baseline « toujours *yes* » (53,7 %). Les raisonnements montraient un repli sur *maybe* à la moindre limite méthodologique. Le prompt a été recalibré sur la convention d'annotation de PubMedQA, **sur un jeu de dev disjoint** (700 questions) : oracle dev 80,0 %.
2. **Sections Results perdues** — L'article gold était retrouvé dans 99 % des cas, mais le contexte ne gardait que les 2 passages les plus proches de la question (Background, Methods). Le *parent‑document retrieval* (recherche sur passages, contexte = article entier) fait passer le RAG naïf de **53,3 % à 82,0 %** sur le dev.

Le jeu de test (300 questions, graine fixe) n'a servi qu'aux mesures finales.

> La latence p50 de MedLens dans l'évaluation (~33 s) est gonflée par l'exécution parallèle (8 requêtes en file devant le reranker CPU) ; ce n'est pas la latence d'une requête isolée.

## Démarrage rapide

```bash
git clone https://github.com/YounesElMajdoubi/medlens && cd medlens
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"            # CPU ; ajoutez MEDLENS_DEVICE=cuda ou mps si dispo
cp .env.example .env               # renseignez DEEPSEEK_API_KEY

make data                          # PubMedQA + corpus ophtalmologie Europe PMC
make index                         # chunking, BM25, embeddings → Qdrant (local, sans serveur)

medlens ask "Le faricimab permet-il d'espacer les injections dans l'œdème maculaire diabétique ?"
make serve   # API  → http://localhost:8000/docs
make ui      # UI   → http://localhost:8501
make eval    # benchmarks → results/
```

Avec Docker (Qdrant serveur + API + UI) :

```bash
docker compose up --build -d
docker compose run --rm api medlens ingest-pubmedqa
docker compose run --rm api medlens index
```

Construire un corpus thématique quelconque :

```bash
medlens ingest-europepmc '"central serous chorioretinopathy" AND treatment' --name csc --max 500 --fulltext
medlens index
```

## API

| Méthode | Route | Description |
|---|---|---|
| `GET` | `/health` | État, taille de l'index, modèles chargés |
| `POST` | `/ask` | Réponse complète : texte, citations, passages, trace de l'agent, tokens, coût |
| `POST` | `/ask/stream` | Server‑Sent Events : `step` (nœuds de l'agent), `token`, `replace` (révision), `answer` |
| `POST` | `/search` | Recherche seule (BM25 / dense / hybride, reranking optionnel) |
| `GET` | `/stats` | Requêtes et coûts cumulés |

```bash
curl -N -X POST localhost:8000/ask/stream -H 'Content-Type: application/json' \
  -d '{"question": "Does SLT reduce IOP as much as prostaglandin analogues?", "options": {"live_search": true}}'
```

Chaque option du pipeline (`retrieval_mode`, `hyde`, `rerank`, `corrective`, `live_search`, `verify`…) est activable par requête — pratique pour comparer les variantes depuis l'UI.

## Structure

```
src/medlens/
├── ingestion/     Europe PMC (REST + full text JATS), PubMedQA, chunking par sections
├── indexing/      BM25 maison, embeddings (E5 / hachage), Qdrant & NumPy, base de connaissances
├── retrieval/     recherche hybride + RRF multi-requêtes, cross-encoder, diversification
├── llm/           client OpenAI-compatible (DeepSeek), cache, coûts, prompts versionnés
├── pipeline/      graphe agentique, citations, recherche live
├── eval/          métriques, bootstrap, McNemar, LLM-juge, benchmarks, rapport + graphiques
├── api/           FastAPI (JSON + SSE)
├── ui/            Streamlit
└── cli.py         `medlens …`
```

## Choix d'ingénierie

- **Agnostique au fournisseur** : DeepSeek par défaut (`deepseek-v4-flash`, ~0,14 $/M tokens en entrée), mais tout endpoint compatible OpenAI fonctionne (OpenAI, Mistral, vLLM, Ollama) via `MEDLENS_LLM_BASE_URL` / `MEDLENS_LLM_MODEL`.
- **Reproductibilité** : température 0, cache SQLite des réponses (relancer une évaluation ne coûte rien), graine fixe pour l'échantillonnage, version des prompts inscrite dans le rapport.
- **Testabilité** : injection de dépendances (`factory.py`) ; les tests tournent sans GPU, sans réseau et sans clé grâce à `FakeLLM` et `HashingEmbedder`.
- **Robustesse** : JSON du LLM parsé de façon tolérante, citations invalides supprimées, échec de la recherche live non bloquant, verrous de thread autour des modèles et de Qdrant embarqué.

## Limites et pistes

- Le LLM‑juge partage les biais du générateur : à compléter par une annotation humaine d'un échantillon (κ de Cohen).
- PubMedQA ne couvre que des abstracts ; un benchmark sur textes intégraux (ex. BioASQ) serait plus exigeant.
- Pistes : fine‑tuning de l'embedder sur des paires question/abstract, filtrage par type d'étude (RCT, méta‑analyse) et score de niveau de preuve, observabilité (Langfuse/OpenTelemetry).

> ⚠️ Outil de recherche documentaire, **pas un dispositif médical** : ne remplace pas le jugement clinique.

## Licence

MIT
