# AI Document Comparison & Contract Analyzer

An **agentic AI system** that compares two versions of a contract (Doc A = baseline, Doc B = revised).
It finds **Changed**, **Missing** and **Added** clauses, detects **cross-clause inconsistencies** inside a
document, rates each risk **High / Medium / Low**, verifies every finding against the source text, and
produces a Markdown / PDF / JSON report. *Category: Advanced RAG & Knowledge Systems.*

> ⚠️ **NOT LEGAL ADVICE.** This tool is an academic demonstration of AI and deep-learning techniques. Its output is generated automatically, may be incomplete or incorrect, and must not be relied upon as legal advice or as a substitute for review by a qualified lawyer. Always have contracts reviewed by a licensed legal professional before signing or acting on them.

---

## 1. Quick start (two commands)

| | Windows | macOS / Linux |
|---|---|---|
| One-time setup | double-click **`setup.bat`** (or run it in a terminal) | `./setup.sh` |
| Start the app | double-click **`run.bat`** | `./run.sh` |

The app opens at **http://localhost:8501**. Click **📂 Load Sample Contracts** → **🔍 Run Analysis**.
No API key is needed: without one the app runs in **Mock mode** (see §4).

---

## 2. Architecture

```mermaid
flowchart TD
    START([START]) --> ING["① Ingestion & Clause-Chunking Agent<br/>parse PDF/DOCX/TXT → clauses<br/>index: ChromaDB (BGE) + BM25"]
    ING --> KG["② Knowledge Graph Agent<br/>entities + roles → networkx graph<br/>rules R1–R4 · cross-doc entity diff"]
    KG --> AL["③ Alignment & Retrieval Agent<br/>dense + BM25 → RRF → cross-encoder<br/>→ one-to-one assignment"]
    AL --> AN["④ Diff & Inconsistency Analyzer Agent<br/>LLM (Groq / OpenAI) or rule analyzer"]
    AN --> CR{"⑤ Critic / Verification Agent<br/>refs exist? quotes verbatim?<br/>numbers grounded? (LLM check)"}
    CR -- "rejected AND retry_count < 1" --> AN
    CR -- "otherwise" --> RE["⑥ Executive Summary & Disclaimer Agent<br/>overall risk · summary · MD/PDF/JSON"]
    RE --> END([END])
```

**The neural part (retrieve-then-rerank):**

```
Clause A ──► BGE bi-encoder ──► 384-d vector ──► ChromaDB top-5 ─┐
        └──► BM25 keywords (keeps "30", "400000") ─► top-5 ──────┴─► RRF (k=60) ─► candidates
candidates ──► cross-encoder (A and B read together) ──► sigmoid ──► ce_score
combined = 0.50·cosine + 0.35·ce_score + 0.15·title_cosine  ──►  greedy one-to-one ≥ 0.88
unmatched A ⇒ MISSING      unmatched B ⇒ ADDED      matched & identical ⇒ UNCHANGED, else CHANGED
```

| File | Role |
|---|---|
| `config.py` | every setting: models, weights, threshold, severity rubric, disclaimer |
| `data_generator.py` | creates the 2 synthetic contract pairs (txt/pdf/docx) + `expected.json` |
| `download_models.py` | pre-downloads the two Hugging Face models |
| `document_parser.py` | file → text → clauses (structure-aware chunking) |
| `rag_engine.py` | embeddings, ChromaDB, BM25, RRF, cross-encoder, clause alignment |
| `knowledge_graph.py` | entity extraction, graph, inconsistency rules R1–R4, pyvis drawing |
| `llm_client.py` | Groq / OpenAI / mock, JSON mode, retries, model fallback |
| `rule_analyzer.py` | word diff, verbatim quotes, numeric changes, party swaps, severity rubric |
| `agents.py` | the six LangGraph agents |
| `graph.py` | `ContractState` + the compiled `StateGraph` |
| `report_generator.py` | Markdown, PDF and JSON reports |
| `app.py` | Streamlit UI |
| `run_demo.py` | command-line demo (backup for the exam) |
| `evaluate.py` | precision / recall / F1 against `expected.json` |
| `tests/` | 63 pytest tests incl. Streamlit `AppTest` (+1 optional live-Groq test) |

---

## 3. Manual setup, step by step

### Windows (PowerShell)

```powershell
cd "C:\dj\work\irm\vanshika project"
py -3.12 -m venv .venv                      # or: py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1                # see Troubleshooting if this is blocked
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env                 # then (optionally) paste a Groq key into .env
python download_models.py                   # ~200 MB, once
python data_generator.py                    # creates sample_data/
streamlit run app.py
```

### macOS / Linux

```bash
cd "/path/to/vanshika project"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env                        # then (optionally) paste a Groq key into .env
python download_models.py
python data_generator.py
streamlit run app.py
```

### Other useful commands (with the venv active)

```bash
python run_demo.py --pair 1 --format pdf    # CLI demo: software services pair, PDF files
python run_demo.py --pair 2 --format docx   # CLI demo: commercial lease pair, DOCX files
python run_demo.py --doc-a old.pdf --doc-b new.pdf   # your own documents
python evaluate.py                          # precision / recall / F1 (mock mode)
python evaluate.py --llm                    # same, using the LLM from .env
pytest -q                                   # 63 tests, mock mode, about 1 minute
```

Reports are written to `reports/<timestamp>_<name>.md|.pdf|.json`.

---

## 4. Mock mode vs LLM mode

| | Mock mode (default, offline) | LLM mode |
|---|---|---|
| When | no API key in `.env` | `GROQ_API_KEY` (or `OPENAI_API_KEY`) set |
| Sidebar badge | 🟡 Mock (offline rule-based) | 🟢 Groq (llama-3.3-70b-versatile) |
| Embeddings, BM25, cross-encoder, knowledge graph | **real** | **real** |
| Clause summaries / risk text | templates from `rule_analyzer.py` | written by the LLM |
| Critic | checks (a)–(c) | checks (a)–(c) + LLM "is this supported?" check |

**Only the LLM is mocked.** All neural models always run. If the LLM fails (rate limit, network,
deprecated model) the pipeline automatically falls back to the rule analyzer for that item.

### Get a free Groq key (no credit card)

1. Open **https://console.groq.com** and sign in with Google or e-mail.
2. In the left menu choose **API Keys** → **Create API Key**, give it any name, copy the key (starts with `gsk_`).
3. Open the file **`.env`** in this folder (created by setup) and paste it after `GROQ_API_KEY=`.
4. Restart the app. The sidebar badge turns 🟢.

Alternatively paste the key into the sidebar's password box; it is used **for that browser session only**
and never written to disk. Keys are never printed or logged.

---

## 5. Troubleshooting

| Problem | Fix |
|---|---|
| `Activate.ps1 cannot be loaded because running scripts is disabled` | Run once: `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`, or skip activation and call `.\.venv\Scripts\python -m streamlit run app.py`. `run.bat` does not need it. |
| `py` / `python` not found | Install Python 3.11 from python.org and tick **Add python.exe to PATH**. |
| Model download slow / offline | Run `python download_models.py` once on good Wi-Fi; models are then cached in `~/.cache/huggingface` and the app works offline. Behind a proxy set `HTTPS_PROXY`. |
| Port 8501 busy | `streamlit run app.py --server.port 8502` |
| Groq `429 rate limit` | Free tier limit; the client retries 3× with backoff and then falls back to rules. Wait a minute or use Mock mode. |
| Groq model deprecated | The client automatically switches to a current Llama 70B / *versatile* model. You can also set `GROQ_MODEL=` in `.env`. |
| `torch` / `numpy` install errors | Make sure you use Python 3.10–3.12 (64-bit). Delete `.venv` and run `setup.bat` again. On Windows install the *Microsoft Visual C++ Redistributable* if a DLL fails to load. |
| `DLL load failed … Application Control policy has blocked this file` (Windows Smart App Control) | Usually a one-off reputation check on a freshly installed package; run the command again. If it persists, turn Smart App Control off or reinstall the package. |
| "No extractable text — OCR not supported" | The PDF is a scanned image; use a text PDF, DOCX or TXT. |
| Want to use the GPU (RTX 50-series) | Optional: `pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu128`. The sidebar then shows the GPU. CPU is fast enough for these small models. |

---

## 6. Design Decisions

Choices made where the brief left room (recorded as the brief requires):

1. **Location & layout.** Built in the user's existing `vanshika project` folder with the brief's flat layout (no packages). The pre-existing empty `main.py` was left untouched.
2. **Match threshold = 0.88 (not ≈ 0.55).** Measured on the samples: the weakest *true* changed pair scores 0.949, but the best *wrong* pair left after one-to-one matching (Renewal Option ↔ Redevelopment) scores 0.811, because the ms-marco cross-encoder (trained on web search) gives ~0.98 to almost any two lease clauses. 0.88 sits in the middle (≈ 0.07 margin both sides). Weights kept at 0.50 / 0.35 / 0.15.
3. **Cross-encoder on the full A×B grid** (~170 pairs, a few seconds on CPU) so the UI can show a complete heatmap; only RRF candidates (dense top-5 ∪ BM25 top-5) are allowed in the assignment.
4. **ChromaDB 1.x**: one in-memory collection per run (`configuration={"hnsw": {"space": "cosine"}}`, `embedding_function=None`, our own BGE vectors) — deleted right after alignment.
5. **Preamble** is clause `0` and is aligned like any other clause (it is unchanged in the samples).
6. **Clause text normalisation**: body lines are joined and whitespace collapsed, so PDF, DOCX and TXT give byte-identical clause text (tested). Hyphens at line breaks are kept (`lock-in` is a real hyphen).
7. **Knowledge-graph roles** come from keyword rules around each number (e.g. `six (6) months' Rent` → `months_multiplier`). **R3 skips notice periods, cure periods and percentages**, which legitimately differ by purpose in real contracts; payment-timing roles are handled by R1 so the same conflict is not reported twice.
8. **One finding per changed clause pair.** Quotes are the full sentences that contain the changed words, copied as exact substrings (verbatim by construction).
9. **Severity rubric is a floor.** In LLM mode the final severity is `max(LLM severity, rubric severity)`, so the LLM can raise but never lower a risk. Inconsistencies are Medium (payment timing / amounts in the rubric).
10. **Critic check (c)** grounds summary numbers only in the real clause text, so a hallucinated quote cannot "prove" its own invented number (a test caught this during the build).
11. **The LLM client travels in LangGraph's run config, not in the state**, so an API key can never end up in a report or JSON file.
12. **Missing / Added quotes are always rule-based** (first sentences of the clause); the LLM only writes the explanation. The optional LLM enrichment of the knowledge graph was not added, to keep free-tier calls low; the KG is fully deterministic.
13. **Overall risk**: weighted score (High 3, Medium 2, Low 1); `≥ 9` → High, `≥ 4` → Medium, else Low (`config.OVERALL_RISK_THRESHOLDS`).
14. **PDF report** uses built-in Helvetica, which cannot draw emoji, so the PDF disclaimer omits the ⚠️ symbol; the wording is otherwise identical. Currency is always written "INR".
15. **pyvis** uses `cdn_resources="in_line"` so the interactive graph also works offline in the exam hall.
16. **Reproducible sample data**: PDFs (reportlab invariant mode) and DOCX files (fixed zip timestamps) are byte-identical every time `data_generator.py` runs.
17. **Streamlit 1.67** deprecates `use_container_width`, so the app uses `width="stretch"`.
18. **PyTorch** is the default PyPI (CPU) build; the RTX 5050 needs a CUDA 12.8+ build, documented as optional above.
19. **Git**: a repo-local identity was copied from the user's NNDL project so commits work.

---

## 7. Evaluation

`python evaluate.py` runs both pairs in all three formats (6 runs) in mock mode:

| category | TP | FP | FN | precision | recall | F1 |
|---|---|---|---|---|---|---|
| changed | 15 | 0 | 0 | 100% | 100% | 1.00 |
| missing | 6 | 0 | 0 | 100% | 100% | 1.00 |
| added | 6 | 0 | 0 | 100% | 100% | 1.00 |
| inconsistency | 6 | 0 | 0 | 100% | 100% | 1.00 |

All severities meet the `min_severity` values in `expected.json`. Note that this is a small synthetic
benchmark with planted changes; it shows the pipeline works, not that it generalises (see §8).

---

## 8. Limitations & Future Work

**Limitations**
- Evaluated only on two synthetic contract pairs; thresholds and keyword rules were tuned on them.
- Chunking needs numbered/labelled headings; otherwise it falls back to paragraphs.
- No OCR: scanned PDFs are rejected with a friendly message.
- A clause that is both renamed **and** heavily rewritten may show up as Missing + Added.
- The cross-encoder was trained on web search (MS MARCO), not legal text, so it saturates on same-domain clauses.
- Knowledge-graph roles are keyword rules for English, India-style contracts (INR, "thirty (30) days").
- Mock-mode summaries are templates; they are accurate but not eloquent.

**Future work**
- Fine-tune the bi-encoder / cross-encoder on legal data (e.g. CUAD, LegalBERT) with contrastive learning.
- Optimal (Hungarian) assignment instead of greedy; calibrate cross-encoder scores (temperature scaling).
- LLM-assisted entity extraction for the knowledge graph; more rules (e.g. lock-in vs termination rights).
- OCR for scanned contracts; clause-type classification; multilingual contracts.
- A larger, real-world (anonymised) evaluation set.

---

> ⚠️ **NOT LEGAL ADVICE.** This tool is an academic demonstration of AI and deep-learning techniques. Its output is generated automatically, may be incomplete or incorrect, and must not be relied upon as legal advice or as a substitute for review by a qualified lawyer. Always have contracts reviewed by a licensed legal professional before signing or acting on them.
