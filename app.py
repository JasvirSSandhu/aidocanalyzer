"""
app.py — Streamlit web interface for the AI Contract Analyzer.

Run with:  streamlit run app.py      (or run.bat / ./run.sh)

Layout:
  * permanent NOT-LEGAL-ADVICE banner (cannot be dismissed)
  * sidebar: LLM mode badge, session-only Groq key, advanced settings, pipeline diagram, device
  * input: load a sample pair or upload two documents; preview of detected clauses
  * "Run Analysis": live status of each LangGraph agent
  * results: metrics row + 6 tabs (summary, changed, missing/added, inconsistencies, KG, download)
"""

from __future__ import annotations

import logging

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

import config
import knowledge_graph as kg
import rag_engine
import report_generator
from document_parser import DocumentError, load_document, split_into_clauses
from graph import NODE_LABELS, run_pipeline
from llm_client import get_llm
from rule_analyzer import diff_html

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("app")

st.set_page_config(layout="wide", page_title="AI Contract Analyzer", page_icon="⚖️")

SEV_EMOJI = {"High": "🔴", "Medium": "🟠", "Low": "🟢"}
NODE_ORDER = list(NODE_LABELS)

# ======================================================================================
# Permanent disclaimer banner (top of every page, cannot be dismissed)
# ======================================================================================
st.markdown(
    f"""<div style="background:#FFF3CD;border-left:8px solid #DC3545;border-radius:6px;padding:14px 18px;
    margin-bottom:14px;color:#3d2b00;font-size:0.95rem;line-height:1.45;">
    <span style="color:#DC3545;font-weight:800;">⚠️ NOT LEGAL ADVICE.</span> {config.DISCLAIMER_BODY}</div>""",
    unsafe_allow_html=True,
)


# ======================================================================================
# Helpers
# ======================================================================================
@st.cache_resource(show_spinner=False)
def load_models_cached() -> str:
    """Load both transformer models once per server process."""
    rag_engine.load_models()
    return rag_engine.get_device()


def badge(severity: str) -> str:
    color = config.SEVERITY_COLORS.get(severity, "#6c757d")
    return (f'<span style="background:{color};color:white;padding:2px 10px;border-radius:12px;'
            f'font-weight:600;font-size:0.85em;">{SEV_EMOJI.get(severity, "")} {severity}</span>')


def verified_badge(finding: dict) -> str:
    if finding.get("verified"):
        return ('<span style="background:#d1e7dd;color:#0f5132;padding:2px 10px;border-radius:12px;'
                'font-size:0.85em;font-weight:600;">✅ Verified</span>')
    return ('<span style="background:#f8d7da;color:#842029;padding:2px 10px;border-radius:12px;'
            'font-size:0.85em;">Unverified</span>')


def clause_ref(finding: dict, side: str) -> str:
    return report_generator.clause_label(finding, side)


def reset_results() -> None:
    for key in ("result", "pdf_bytes"):
        st.session_state.pop(key, None)


def set_documents(text_a: str, text_b: str, name_a: str, name_b: str, report_name: str) -> None:
    st.session_state.update(doc_a_text=text_a, doc_b_text=text_b, doc_a_name=name_a, doc_b_name=name_b,
                            report_name=report_name)
    reset_results()


@st.cache_data(show_spinner=False)
def pyvis_html(graph_data: dict) -> str:
    return kg.render_pyvis(graph_data)


# ======================================================================================
# Sidebar
# ======================================================================================
with st.sidebar:
    st.header("⚖️ Contract Analyzer")
    session_key = st.text_input("Groq API key (optional, this session only)", type="password",
                                key="groq_key_input",
                                help="Used only in memory for this browser session; never written to disk. "
                                     "Leave blank to use the key in .env or offline Mock mode.")
    llm_preview = get_llm(api_key_override=session_key or None)
    if llm_preview.is_mock:
        st.markdown("**LLM mode:** 🟡 Mock (offline rule-based)")
        st.caption("Add a free Groq key in `.env` or above for LLM-written analysis. "
                   "Embeddings, BM25, cross-encoder and the knowledge graph always run for real.")
    else:
        st.markdown(f"**LLM mode:** 🟢 {llm_preview.label}")

    with st.expander("Advanced"):
        threshold = st.slider("Match threshold (combined score)", 0.50, 0.99, float(config.MATCH_THRESHOLD), 0.01,
                              key="threshold", help="Below this score two clauses are NOT considered the same clause.")
        top_k = st.slider("Top-k candidates (dense + BM25)", 1, 10, int(config.TOP_K), key="top_k")
        st.caption(f"Weights: dense {config.W_DENSE} · cross-encoder {config.W_CE} · title {config.W_TITLE}")

    st.subheader("Agent pipeline")
    st.code(
        "START\n  ↓\n① Ingestion & Chunking\n  ↓\n② Knowledge Graph (R1–R4)\n  ↓\n"
        "③ Alignment: Dense+BM25 → RRF\n     → Cross-encoder → 1-to-1\n  ↓\n"
        "④ Analyzer   ◄──┐ retry (max 1)\n  ↓              │\n⑤ Critic ────────┘\n  ↓\n"
        "⑥ Report + Disclaimer\n  ↓\nEND", language=None)

    st.subheader("Device")
    device = rag_engine.get_device()
    if device == "cuda":
        import torch

        st.markdown(f"🟢 GPU: {torch.cuda.get_device_name(0)}")
    else:
        st.markdown("🖥️ CPU (models are small; no GPU needed)")
    st.caption(f"Embeddings: {config.EMBEDDING_MODEL}  \nReranker: {config.CROSS_ENCODER_MODEL}")


# ======================================================================================
# Input section
# ======================================================================================
st.title("AI Document Comparison & Contract Analyzer")
st.caption("Compare a baseline contract (Doc A) with a revised version (Doc B): changed, missing and added clauses, "
           "cross-clause inconsistencies and risk — using hybrid RAG, a cross-encoder, a knowledge graph and "
           "a LangGraph multi-agent workflow.")

source = st.radio("Input", ["📂 Load Sample Contracts", "⬆️ Upload your own"], horizontal=True,
                  key="input_mode", label_visibility="collapsed")

if source == "📂 Load Sample Contracts":
    col_pair, col_fmt, col_btn = st.columns([3, 1, 2])
    pair_label = col_pair.selectbox("Sample pair", list(config.SAMPLE_PAIRS), key="sample_pair")
    fmt = col_fmt.selectbox("Format", ["PDF", "TXT", "DOCX"], key="sample_format")
    col_btn.write("")
    if col_btn.button("📂 Load Sample Contracts", key="load_sample", width="stretch"):
        folder = config.SAMPLE_DATA_DIR / config.SAMPLE_PAIRS[pair_label]
        try:
            if not (folder / "v1.txt").exists():
                import data_generator

                data_generator.generate_all()
            ext = fmt.lower()
            set_documents(load_document(folder / f"v1.{ext}"), load_document(folder / f"v2.{ext}"),
                          f"{pair_label} v1.{ext}", f"{pair_label} v2.{ext}", f"{folder.name}_{ext}")
            st.success(f"Loaded {pair_label} ({fmt}): v1 as Doc A, v2 as Doc B.")
        except DocumentError as exc:
            st.error(str(exc))
else:
    col_a, col_b = st.columns(2)
    upload_a = col_a.file_uploader("Doc A — Baseline", type=["pdf", "docx", "txt"], key="upload_a")
    upload_b = col_b.file_uploader("Doc B — Revised", type=["pdf", "docx", "txt"], key="upload_b")
    if upload_a and upload_b:
        signature = (upload_a.name, upload_a.size, upload_b.name, upload_b.size)
        if st.session_state.get("upload_signature") != signature:
            try:
                text_a = load_document(upload_a.getvalue(), upload_a.name)
                text_b = load_document(upload_b.getvalue(), upload_b.name)
                set_documents(text_a, text_b, upload_a.name, upload_b.name,
                              f"{upload_a.name.rsplit('.', 1)[0]}_vs_{upload_b.name.rsplit('.', 1)[0]}")
                st.session_state["upload_signature"] = signature
            except DocumentError as exc:
                st.error(str(exc))

docs_ready = bool(st.session_state.get("doc_a_text") and st.session_state.get("doc_b_text"))
if docs_ready:
    preview_a, preview_b = st.columns(2)
    for column, key, label in ((preview_a, "a", "Doc A — Baseline"), (preview_b, "b", "Doc B — Revised")):
        clauses = split_into_clauses(st.session_state[f"doc_{key}_text"], key.upper())
        with column.expander(f"{label}: {st.session_state[f'doc_{key}_name']} — {len(clauses)} clauses detected"):
            st.dataframe(pd.DataFrame([{"§": c["clause_number"], "Title": c["clause_title"],
                                        "Words": len(c["text"].split())} for c in clauses]),
                         hide_index=True, width="stretch")
else:
    st.info("Load a sample pair or upload two documents to begin.")

# ======================================================================================
# Run the agent pipeline
# ======================================================================================
if st.button("🔍 Run Analysis", type="primary", key="run_analysis", disabled=not docs_ready):
    reset_results()
    try:
        with st.spinner("Loading neural models… (first run downloads ~200 MB of models)"):
            load_models_cached()
        llm = get_llm(api_key_override=st.session_state.get("groq_key_input") or None)
        with st.status("Running the multi-agent pipeline…", expanded=True) as status:
            slots = {node: st.empty() for node in NODE_ORDER}
            for node in NODE_ORDER:
                slots[node].markdown(f"⬜ {NODE_LABELS[node]}")
            slots[NODE_ORDER[0]].markdown(f"⏳ {NODE_LABELS[NODE_ORDER[0]]} — running…")
            seen: dict[str, int] = {}

            def on_update(node: str, update: dict) -> None:
                seen[node] = seen.get(node, 0) + 1
                seconds = sum((update.get("agent_timings") or {}).values())
                suffix = f" (pass {seen[node]})" if seen[node] > 1 else ""
                slots[node].markdown(f"✅ {NODE_LABELS[node]}{suffix} — {seconds:.2f}s")
                if node == "critic_agent" and update.get("critic_decision") == "retry":
                    nxt = "analyzer_agent"
                else:
                    index = NODE_ORDER.index(node)
                    nxt = NODE_ORDER[index + 1] if index + 1 < len(NODE_ORDER) else None
                if nxt:
                    slots[nxt].markdown(f"⏳ {NODE_LABELS[nxt]} — running…")

            result = run_pipeline(
                st.session_state["doc_a_text"], st.session_state["doc_b_text"],
                st.session_state["doc_a_name"], st.session_state["doc_b_name"],
                settings={"threshold": threshold, "top_k": top_k,
                          "report_name": st.session_state.get("report_name", "comparison")},
                llm=llm, on_update=on_update)
            status.update(label=f"Analysis complete — {len(result['findings'])} verified findings", state="complete",
                          expanded=False)
        st.session_state["result"] = result
    except DocumentError as exc:
        st.error(f"Could not read a document: {exc}")
    except Exception as exc:  # never show a raw traceback to the user
        logger.exception("Pipeline failed")
        st.error(f"Sorry — the analysis failed ({type(exc).__name__}: {exc}). Check that both files are text-based "
                 "contracts, then try again. Mock mode always works offline.")

# ======================================================================================
# Results
# ======================================================================================
result = st.session_state.get("result")
if result:
    findings = result["findings"]
    by_type = {k: [f for f in findings if f["type"] == k] for k in ("changed", "missing", "added", "inconsistency")}
    risk = result["overall_risk"]

    with st.expander("View agent logs"):
        st.code("\n".join(result.get("logs", [])), language=None)
        st.caption("Agent timings (s): " + ", ".join(f"{k} {v}" for k, v in result.get("agent_timings", {}).items()))

    st.divider()
    m_risk, m_changed, m_missing, m_added, m_incon, m_high = st.columns(6)
    m_risk.markdown(
        f"""<div style="border-radius:10px;padding:8px 12px;background:{config.SEVERITY_COLORS[risk]};color:white;">
        <div style="font-size:0.85rem;">Overall Risk</div><div style="font-size:1.8rem;font-weight:800;">
        {SEV_EMOJI[risk]} {risk}</div></div>""", unsafe_allow_html=True)
    m_changed.metric("✏️ Changed", len(by_type["changed"]))
    m_missing.metric("➖ Missing", len(by_type["missing"]))
    m_added.metric("➕ Added", len(by_type["added"]))
    m_incon.metric("⚠️ Inconsistencies", len(by_type["inconsistency"]))
    m_high.metric("🔴 High severity", sum(f["severity"] == "High" for f in findings))

    tabs = st.tabs(["📋 Executive Summary", "✏️ Changed Clauses", "➖➕ Missing / Added Clauses",
                    "⚠️ Inconsistencies", "🕸️ Knowledge Graph", "⬇️ Download Report"])

    # ---- 1. Executive summary ------------------------------------------------------
    with tabs[0]:
        st.subheader("Executive Summary")
        st.markdown(f"Overall risk: {badge(risk)} &nbsp; (weighted score {result['risk_score']}; "
                    f"High = 3, Medium = 2, Low = 1) &nbsp; · &nbsp; LLM mode: **{result.get('llm_label', '')}**",
                    unsafe_allow_html=True)
        st.write(result["executive_summary"])

        st.markdown("#### Risk breakdown")
        table = pd.DataFrame([{"ID": f["finding_id"], "Type": f["type"].capitalize(), "Clause A": clause_ref(f, "a"),
                               "Clause B": clause_ref(f, "b"), "Severity": f["severity"], "Summary": f["summary"]}
                              for f in findings])
        if not table.empty:
            def color_severity(value: str) -> str:
                return f"background-color:{config.SEVERITY_COLORS.get(value, '')};color:white;font-weight:600"

            st.dataframe(table.style.map(color_severity, subset=["Severity"]), hide_index=True,
                         width="stretch")
        else:
            st.success("No differences found between the two documents.")

        chart_col, heat_col = st.columns([1, 2])
        with chart_col:
            counts = {sev: sum(f["severity"] == sev for f in findings) for sev in ("High", "Medium", "Low")}
            bar = go.Figure(go.Bar(x=list(counts), y=list(counts.values()), text=list(counts.values()),
                                   marker_color=[config.SEVERITY_COLORS[s] for s in counts]))
            bar.update_layout(title="Findings by severity", height=380, margin={"l": 10, "r": 10, "t": 40, "b": 10},
                              yaxis={"dtick": 1})
            st.plotly_chart(bar, width="stretch")
        with heat_col:
            matrix = result["score_matrix"]
            heat = go.Figure(go.Heatmap(z=matrix["combined"], x=matrix["b_labels"], y=matrix["a_labels"],
                                        colorscale="Blues", zmin=0, zmax=1,
                                        hovertemplate="A: %{y}<br>B: %{x}<br>combined: %{z:.3f}<extra></extra>"))
            heat.update_layout(title="Clause alignment heatmap (combined score)", height=520,
                               margin={"l": 10, "r": 10, "t": 40, "b": 10}, yaxis={"autorange": "reversed"})
            st.plotly_chart(heat, width="stretch")
            st.caption("How the neural models matched clauses: each cell = 0.5 × bi-encoder cosine + 0.35 × "
                       "cross-encoder score + 0.15 × title cosine. Bright diagonal-ish cells are matches; "
                       "rows with no bright cell are Missing, columns with none are Added.")

    # ---- 2. Changed clauses -----------------------------------------------------------
    with tabs[1]:
        if not by_type["changed"]:
            st.info("No changed clauses.")
        clauses = {c["clause_id"]: c for c in result["clauses_a"] + result["clauses_b"]}
        for f in by_type["changed"]:
            with st.container(border=True):
                st.markdown(f"**{f['finding_id']} · {clause_ref(f, 'a')} ↔ {clause_ref(f, 'b')}** &nbsp; "
                            f"{badge(f['severity'])} &nbsp; {verified_badge(f)}", unsafe_allow_html=True)
                left_html, right_html = diff_html(clauses[f["clause_a_ref"]]["text"], clauses[f["clause_b_ref"]]["text"])
                left, right = st.columns(2)
                box = "border:1px solid #ddd;border-radius:6px;padding:10px;line-height:1.6;font-size:0.93rem;"
                left.markdown(f"<div style='{box}'><b>Doc A (Baseline)</b><br>{left_html}</div>", unsafe_allow_html=True)
                right.markdown(f"<div style='{box}'><b>Doc B (Revised)</b><br>{right_html}</div>", unsafe_allow_html=True)
                st.markdown(f"**What changed:** {f['summary']}")
                st.markdown(f"**Why it matters:** {f['risk_explanation']}")
                scores = f.get("scores") or {}
                if scores:
                    st.caption(f"Category: {f['category']} · source: {f['source']} · cosine {scores.get('cosine', 0):.3f}"
                               f" · cross-encoder {scores.get('ce_score', 0):.3f} · title {scores.get('title_cosine', 0):.3f}"
                               f" · combined {scores.get('combined', 0):.3f} · dense rank {scores.get('dense_rank')}"
                               f" · BM25 rank {scores.get('bm25_rank')} · RRF {scores.get('rrf_score')}")
                st.caption(f.get("verification_note", ""))

    # ---- 3. Missing / Added --------------------------------------------------------------
    with tabs[2]:
        col_missing, col_added = st.columns(2)
        all_clauses = {c["clause_id"]: c for c in result["clauses_a"] + result["clauses_b"]}
        for column, kind, side, tint, title in (
                (col_missing, "missing", "a", "#f8d7da", "➖ Missing from Doc B (was in Doc A)"),
                (col_added, "added", "b", "#d1e7dd", "➕ Added in Doc B (not in Doc A)")):
            with column:
                st.subheader(title)
                if not by_type[kind]:
                    st.info(f"No {kind} clauses.")
                for f in by_type[kind]:
                    clause = all_clauses[f[f"clause_{side}_ref"]]
                    st.markdown(
                        f"""<div style="background:{tint};border-radius:8px;padding:12px;margin-bottom:10px;">
                        <b>{f['finding_id']} · {clause_ref(f, side)}</b> &nbsp; {badge(f['severity'])}
                        <p style="margin:8px 0;font-size:0.92rem;">{clause['text']}</p>
                        <b>Risk:</b> {f['risk_explanation']}</div>""", unsafe_allow_html=True)
                    st.caption(f"{f['summary']}  Best (rejected) candidate: {f.get('scores', {}).get('best_candidate')} "
                               f"(combined {f.get('scores', {}).get('best_combined')}, below threshold).")

    # ---- 4. Inconsistencies -----------------------------------------------------------
    with tabs[3]:
        st.caption("Found by the knowledge-graph rules: R1 payment timing · R2 deposit arithmetic · "
                   "R3 same-role value conflict · R4 jurisdiction conflict. RAG alone cannot see these, because "
                   "both clauses are in the SAME document.")
        if not by_type["inconsistency"]:
            st.success("No internal inconsistencies detected.")
        else:
            st.dataframe(pd.DataFrame([{"ID": f["finding_id"], "Rule": f["category"], "Doc": f.get("doc_id"),
                                        "Clause 1": clause_ref(f, "a"), "Value 1": f.get("value_a"),
                                        "Clause 2": clause_ref(f, "b"), "Value 2": f.get("value_b"),
                                        "Severity": f["severity"]} for f in by_type["inconsistency"]]),
                         hide_index=True, width="stretch")
            for f in by_type["inconsistency"]:
                with st.container(border=True):
                    st.markdown(f"**{f['finding_id']} · {f['category']}** &nbsp; {badge(f['severity'])} &nbsp; "
                                f"{verified_badge(f)}", unsafe_allow_html=True)
                    st.markdown(f"**{clause_ref(f, 'a')}:** “{f['quote_a']}”")
                    st.markdown(f"**{clause_ref(f, 'b')}:** “{f['quote_b']}”")
                    st.markdown(f"**Conflicting values:** `{f.get('value_a')}` vs `{f.get('value_b')}`")
                    st.write(f["risk_explanation"])

    # ---- 5. Knowledge graph -----------------------------------------------------------
    with tabs[4]:
        which = st.radio("Document", ["Doc A — Baseline", "Doc B — Revised"], horizontal=True, key="kg_doc")
        kg_data = result["kg_a"] if which.startswith("Doc A") else result["kg_b"]
        st.markdown(" ".join(
            f'<span style="background:{color};color:white;padding:2px 8px;border-radius:10px;margin-right:4px;'
            f'font-size:0.8rem;">{name}</span>' for name, color in kg.NODE_COLORS.items()), unsafe_allow_html=True)
        st.caption(f"{kg_data['stats']['nodes']} nodes · {kg_data['stats']['edges']} edges · drag nodes, scroll to "
                   "zoom, hover for the source sentence. Edges: MENTIONS, HAS_OBLIGATION, DEFINED_IN, APPLIES_TO.")
        try:
            components.html(pyvis_html(kg_data["graph"]), height=640, scrolling=True)
        except Exception:
            st.plotly_chart(kg.plotly_graph_figure(kg_data["graph"]), width="stretch")
        st.markdown("#### Extracted entities")
        st.dataframe(pd.DataFrame([{"Type": e["type"], "Value": e["display"], "Role": e["role"],
                                    "Clause": f"§{e['clause_number']} {e['clause_title']}"} for e in kg_data["entities"]]),
                     hide_index=True, width="stretch")
        st.markdown("#### Cross-document entity diff (Doc A vs Doc B)")
        diff_df = pd.DataFrame(result["entity_diff"])
        if not diff_df.empty:
            status_colors = {"changed": "#FFE5B4", "only in A": "#f8d7da", "only in B": "#d1e7dd", "same": ""}
            st.dataframe(diff_df.style.map(lambda v: f"background-color:{status_colors.get(v, '')}", subset=["status"]),
                         hide_index=True, width="stretch")

    # ---- 6. Download ------------------------------------------------------------------
    with tabs[5]:
        if "pdf_bytes" not in st.session_state:
            st.session_state["pdf_bytes"] = report_generator.build_pdf(result)
        name = st.session_state.get("report_name", "comparison")
        d1, d2, d3 = st.columns(3)
        d1.download_button("⬇️ Markdown report", result["report_markdown"], file_name=f"{name}_report.md",
                           mime="text/markdown", width="stretch", key="dl_md")
        d2.download_button("⬇️ PDF report", st.session_state["pdf_bytes"], file_name=f"{name}_report.pdf",
                           mime="application/pdf", width="stretch", key="dl_pdf")
        d3.download_button("⬇️ JSON data", report_generator.build_json(result), file_name=f"{name}_report.json",
                           mime="application/json", width="stretch", key="dl_json")
        if result.get("report_paths"):
            st.caption("Also saved on disk: " + " · ".join(result["report_paths"].values()))
        with st.container(height=600, border=True):
            st.markdown(result["report_markdown"])
