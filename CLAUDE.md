# CLAUDE.md — Build Brief: AI Document Comparison & Contract Analyzer

> **To Claude Code:** This file is the complete specification for this project. The project has
> already been built end-to-end; treat this file as the spec for any fixes or changes.
> The user is a beginner preparing for a Neural Networks & Deep Learning end-semester practical/viva.

---

## 0. Operating Rules

1. Work autonomously; record ambiguous choices under "Design Decisions" in `README.md`.
2. No placeholders (`TODO`, `pass  # implement`, `...`). Every file complete and runnable.
3. Verify every change: run `pytest -q` (mock mode) before committing. Don't continue on a red test.
4. Always run Python through the venv: `.venv\Scripts\python` (Windows) / `.venv/bin/python` (macOS/Linux).
5. Beginner-friendly code: header docstring per file, type hints, short comments; 2–4 line plain-English
   comments wherever a neural-network concept is used (embeddings, cosine, cross-encoder, attention).
6. Never print, log or commit API keys. `.env` is git-ignored.
7. Commit after each logical change.

---

## 1. Project Summary

| Item | Value |
|---|---|
| **Title** | AI Document Comparison and Contract Analyzer |
| **Category** | Advanced RAG & Knowledge Systems |
| **Objective** | An agentic AI system that compares two versions of a contract (Doc A = Baseline, Doc B = Revised). It finds **Changed**, **Missing** and **Added** clauses, detects **cross-clause inconsistencies**, assigns risk severity, and produces a verified report. |
| **Mandatory** | A prominent **Non-Legal-Advice Disclaimer** in the UI (permanent banner) and in **every** generated report (top and bottom), in Markdown and PDF alike. |

### Exact disclaimer text (stored once in `config.py`)

> ⚠️ **NOT LEGAL ADVICE.** This tool is an academic demonstration of AI and deep-learning techniques. Its output is generated automatically, may be incomplete or incorrect, and must not be relied upon as legal advice or as a substitute for review by a qualified lawyer. Always have contracts reviewed by a licensed legal professional before signing or acting on them.

---

## 2. Tech Stack

| Layer | Choice |
|---|---|
| Language | Python 3.12 (3.10+ acceptable) |
| Agent framework | LangGraph (`StateGraph`, typed state, conditional edges, streaming) |
| Dense embeddings | `sentence-transformers` + `BAAI/bge-small-en-v1.5`, `normalize_embeddings=True` |
| Vector DB | ChromaDB in-memory `EphemeralClient`, telemetry off, our own embeddings (no default ONNX model) |
| Sparse retrieval | `rank-bm25` `BM25Okapi`; tokenizer lowercases and keeps numbers (`4,00,000` → `400000`) |
| Fusion | Reciprocal Rank Fusion, k = 60 |
| Neural reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2`, sigmoid on logits → 0–1 |
| LLM | Groq (`llama-3.3-70b-versatile`) or OpenAI (`gpt-4o-mini`) from `.env`, JSON mode; falls back to a current Llama 70B model if deprecated |
| Mock mode | Deterministic rule-based stand-in for the LLM when no key is set. **Only the LLM is mocked.** |
| Parsing | `pypdf`, `python-docx`, `.txt` |
| Knowledge graph | `networkx` + `pyvis`; `plotly` for charts |
| UI | Streamlit |
| Reports | Markdown + PDF (`reportlab`) + JSON. Use "INR", never the rupee symbol. |
| Testing | `pytest` + `streamlit.testing.v1.AppTest` |

GPU: use `cuda` if `torch.cuda.is_available()`, else CPU. Do not force a CUDA torch build in setup.

---

## 3. Folder Structure (flat on purpose)

```
config.py            settings, thresholds, weights, model names, disclaimer, severity rubric
data_generator.py    creates sample_data/ (txt + pdf + docx) + expected.json ground truth
download_models.py   pre-downloads both HF models
document_parser.py   load pdf/docx/txt → text → clause chunks
rag_engine.py        embeddings, ChromaDB, BM25, RRF, cross-encoder, clause alignment
knowledge_graph.py   entity/relation extraction → networkx graph → inconsistency rules → pyvis HTML
llm_client.py        Groq/OpenAI/mock abstraction, JSON mode, retries, fallback
rule_analyzer.py     deterministic diff + severity (mock mode brain + LLM fallback)
agents.py            LangGraph node functions (one per agent)
graph.py             builds/compiles the StateGraph; defines ContractState
report_generator.py  Markdown, PDF, JSON reports
app.py               Streamlit UI
run_demo.py          CLI backup demo
evaluate.py          precision/recall/F1 vs expected.json
sample_data/         pair1_software_services/, pair2_commercial_lease/ (v1/v2 × txt/pdf/docx + expected.json)
reports/             generated reports (git-ignored)
tests/               test_parser, test_rag_engine, test_knowledge_graph, test_pipeline, test_app
```

---

## 4. Synthetic Dataset

Two pairs, each as `.txt`, `.pdf`, `.docx`, banner `SYNTHETIC SAMPLE CONTRACT — FOR ACADEMIC DEMONSTRATION ONLY`.
Heading format `3. FEES AND PAYMENT`; unnumbered preamble; signature block at the end.
Unchanged clauses are character-for-character identical between v1 and v2 (only numbers shift).

**Pair 1 — Software Services Agreement** (Acme Analytics Pvt. Ltd. "Client" / NimbusSoft Technologies Pvt. Ltd. "Vendor"):
Fees and Payment CHANGED (30 → 60 days; creates R1 inconsistency with unchanged Late Payment 30 days);
Confidentiality MISSING; Limitation of Liability CHANGED (mutual 12-month-fees cap with carve-outs →
Vendor-only INR 5,00,000 cap applying to all claims); Vendor's Right to Suspend and Terminate ADDED.

**Pair 2 — Commercial Lease Agreement** (Meridian Realty LLP "Lessor" / BrewHaus Cafes Pvt. Ltd. "Lessee"):
Rent CHANGED (INR 1,50,000 → 1,75,000; creates R2 deposit-arithmetic inconsistency with Security Deposit
INR 9,00,000 = 6 months); Maintenance and Repairs CHANGED (structural repairs shift to Lessee);
Renewal Option MISSING; Lessor's Right to Terminate for Redevelopment ADDED; Governing Law CHANGED
(Bengaluru → Mumbai).

v1 of each pair is internally consistent. `expected.json` holds the ground truth with `min_severity`
(High for Limitation of Liability, Confidentiality, Vendor's Right to Suspend and Terminate,
Maintenance and Repairs, Renewal Option, Lessor's Right to Terminate for Redevelopment; others ≥ Medium).

---

## 5. Core Modules

- **Parser:** structure-aware chunking on headings (`3. TITLE`, `3) Title`, `Clause 3 – Title`,
  `Section 3: Title`, `ARTICLE III`); preamble = clause 0; signature block excluded; paragraph fallback
  if < 3 headings; friendly errors for scanned PDFs / unsupported types.
- **RAG:** dense top-k (Chroma, `where={"doc_id": "B"}`) + BM25 top-k → RRF candidates → cross-encoder →
  `combined = 0.5*cosine + 0.35*ce + 0.15*title_cosine` → one-to-one greedy assignment with
  `MATCH_THRESHOLD`; unmatched A = Missing, unmatched B = Added; identical text = Unchanged.
  Returns all scores + A×B matrix. Deletes the collection after the run.
- **Knowledge graph:** rule-based extraction (parties, INR amounts, durations, percentages,
  jurisdictions, obligations) with roles; `MultiDiGraph`; rules R1 payment timing, R2 deposit arithmetic,
  R3 same-role value conflict, R4 jurisdiction conflict; cross-document entity diff; pyvis render.
- **LLM client:** `LLM_PROVIDER=auto|groq|openai|mock`; JSON mode, temperature 0, timeout, 3 retries with
  exponential backoff; any failure falls back to `rule_analyzer`. Never logs keys.
- **Rule analyzer:** word-level diff, verbatim quotes, numeric changes, party-responsibility swaps,
  severity rubric, templated summaries.

## 6. LangGraph Workflow

```
START → ingestion → knowledge_graph → alignment → analyzer → critic
critic --(rejected AND retry_count < 1)--> analyzer       (self-correction loop)
critic --(otherwise)--> report → END
```

Critic checks: refs exist; quotes verbatim; numbers in summary grounded; (LLM mode) LLM support check.
Failures retry once, then auto-repair with rule quotes or move to the "Rejected by Critic" log.

## 7–8. UI and Reports

Streamlit with a permanent amber/red disclaimer banner, sidebar (mode badge, session-only Groq key,
advanced settings, pipeline diagram, device), sample loader + uploads, live agent status, metrics row and
6 tabs (Executive Summary, Changed, Missing/Added, Inconsistencies, Knowledge Graph, Download).
Reports in `reports/<timestamp>_<pair>.{md,pdf,json}` with the disclaimer at top and bottom.

## 10. Tests

All tests pass in mock mode (`LLM_PROVIDER=mock`, set in `tests/conftest.py`). Run `pytest -q`.
