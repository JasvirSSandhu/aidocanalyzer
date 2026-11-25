"""
report_generator.py — Turns the final pipeline state into Markdown, PDF and JSON reports.

Report order: disclaimer · metadata · executive summary + overall risk · risk breakdown ·
changed clauses (side by side) · missing · added · inconsistencies · critic verification log ·
methodology · disclaimer again.

The NOT-LEGAL-ADVICE disclaimer appears at the top AND bottom of every format.
PDF uses reportlab's built-in Helvetica, which cannot draw emoji or the rupee sign, so the
PDF text is sanitised (we always write "INR" for currency anyway).
"""

from __future__ import annotations

import io
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import config

SEVERITY_EMOJI = {"High": "🔴", "Medium": "🟠", "Low": "🟢"}
TYPE_LABELS = {"changed": "Changed", "missing": "Missing", "added": "Added", "inconsistency": "Inconsistency"}


# --------------------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------------------
def clause_label(finding: dict[str, Any], side: str) -> str:
    ref = finding.get(f"clause_{side}_ref")
    if not ref:
        return "—"
    doc = ref.split("-")[0]
    return f"{doc} §{finding.get(f'clause_{side}_number')} {finding.get(f'clause_{side}_title')}"


def _by_type(state: dict[str, Any], kind: str) -> list[dict[str, Any]]:
    return [f for f in state.get("findings", []) if f["type"] == kind]


def _md_cell(text: str) -> str:
    return (text or "—").replace("|", "\\|").replace("\n", " ")


def _metadata_rows(state: dict[str, Any]) -> list[tuple[str, str]]:
    settings = state.get("settings") or {}
    return [
        ("Baseline (Doc A)", state.get("doc_a_name", "Doc A")),
        ("Revised (Doc B)", state.get("doc_b_name", "Doc B")),
        ("Generated", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        ("LLM mode", state.get("llm_label") or state.get("llm_mode", "mock")),
        ("Embedding model (bi-encoder)", config.EMBEDDING_MODEL),
        ("Reranker (cross-encoder)", config.CROSS_ENCODER_MODEL),
        ("Match threshold / top-k", f"{settings.get('threshold', config.MATCH_THRESHOLD)} / "
                                    f"{settings.get('top_k', config.TOP_K)}"),
        ("Clauses (A / B)", f"{len(state.get('clauses_a', []))} / {len(state.get('clauses_b', []))}"),
    ]


METHODOLOGY = [
    "Ingestion: structure-aware chunking of each document into clauses (headings such as '3. FEES AND PAYMENT').",
    f"Dense retrieval: {config.EMBEDDING_MODEL} bi-encoder embeddings (384-d, normalised) stored in ChromaDB.",
    "Sparse retrieval: BM25 keyword search that keeps exact numbers; fused with dense results by Reciprocal "
    f"Rank Fusion (k = {config.RRF_K}).",
    f"Reranking: {config.CROSS_ENCODER_MODEL} cross-encoder (sigmoid of logits); combined score = "
    f"{config.W_DENSE} x cosine + {config.W_CE} x cross-encoder + {config.W_TITLE} x title cosine; one-to-one "
    "greedy assignment above the match threshold. Unmatched baseline clauses = Missing, unmatched revised = Added.",
    "Knowledge graph: rule-based extraction of parties, amounts, durations, percentages, courts and obligations "
    "into a networkx graph; rules R1 (payment timing), R2 (deposit arithmetic), R3 (same-role conflict) and "
    "R4 (jurisdiction conflict) detect internal inconsistencies.",
    "Analysis: an LLM (or the deterministic rule analyzer in mock mode) describes each difference and assigns "
    "severity using a fixed rubric (the rubric is a floor the LLM cannot go below).",
    "Verification: a Critic agent checks that cited clauses exist, quotes are verbatim and numbers are grounded "
    "in the source; failures are retried once, then auto-repaired or rejected.",
]


# --------------------------------------------------------------------------------------
# Markdown
# --------------------------------------------------------------------------------------
def build_markdown(state: dict[str, Any]) -> str:
    lines: list[str] = ["# AI Contract Comparison Report", "", f"> {config.DISCLAIMER}", ""]

    lines += ["## 1. Metadata", "", "| Field | Value |", "|---|---|"]
    lines += [f"| {k} | {_md_cell(v)} |" for k, v in _metadata_rows(state)]

    risk = state.get("overall_risk", "Low")
    lines += ["", "## 2. Executive Summary", "",
              f"**Overall risk: {SEVERITY_EMOJI.get(risk, '')} {risk}** (weighted score {state.get('risk_score', 0)})",
              "", state.get("executive_summary", ""), ""]

    findings = state.get("findings", [])
    lines += ["## 3. Risk Breakdown", "", "| ID | Type | Clause A | Clause B | Severity | Summary |",
              "|---|---|---|---|---|---|"]
    for f in findings:
        lines.append(f"| {f['finding_id']} | {TYPE_LABELS[f['type']]} | {_md_cell(clause_label(f, 'a'))} | "
                     f"{_md_cell(clause_label(f, 'b'))} | {SEVERITY_EMOJI[f['severity']]} {f['severity']} | "
                     f"{_md_cell(f['summary'])} |")
    if not findings:
        lines.append("| — | — | — | — | — | No differences found |")

    lines += ["", "## 4. Changed Clauses", ""]
    for f in _by_type(state, "changed"):
        lines += [f"### {f['finding_id']} · {clause_label(f, 'a')} ↔ {clause_label(f, 'b')}", "",
                  f"**Severity:** {SEVERITY_EMOJI[f['severity']]} {f['severity']} · **Category:** {f['category']} · "
                  f"{'✅ Verified' if f.get('verified') else '⚠️ Unverified'}", "",
                  "| Doc A (Baseline) | Doc B (Revised) |", "|---|---|",
                  f"| {_md_cell(f['quote_a'])} | {_md_cell(f['quote_b'])} |", "",
                  f"**What changed:** {f['summary']}", "", f"**Why it matters:** {f['risk_explanation']}", ""]
        scores = f.get("scores") or {}
        if scores.get("combined") is not None:
            lines += [f"*Alignment scores — cosine {scores['cosine']:.3f} · cross-encoder {scores['ce_score']:.3f} · "
                      f"combined {scores['combined']:.3f}*", ""]
    if not _by_type(state, "changed"):
        lines += ["No changed clauses.", ""]

    for title, kind, side in (("## 5. Missing Clauses (in Doc A, not in Doc B)", "missing", "a"),
                              ("## 6. Added Clauses (in Doc B, not in Doc A)", "added", "b")):
        lines += [title, ""]
        items = _by_type(state, kind)
        for f in items:
            lines += [f"### {f['finding_id']} · {clause_label(f, side)} — {SEVERITY_EMOJI[f['severity']]} {f['severity']}",
                      "", f"> {f[f'quote_{side}']}", "", f"**Summary:** {f['summary']}", "",
                      f"**Why it matters:** {f['risk_explanation']}", ""]
        if not items:
            lines += [f"No {kind} clauses.", ""]

    lines += ["## 7. Cross-Clause Inconsistencies", ""]
    incons = _by_type(state, "inconsistency")
    for f in incons:
        lines += [f"### {f['finding_id']} · {f['category']} — {SEVERITY_EMOJI[f['severity']]} {f['severity']}", "",
                  f"- **{clause_label(f, 'a')}:** \"{f['quote_a']}\"", f"- **{clause_label(f, 'b')}:** \"{f['quote_b']}\"",
                  f"- **Conflicting values:** {f.get('value_a', '')} vs {f.get('value_b', '')}", "",
                  f"{f['risk_explanation']}", ""]
    if not incons:
        lines += ["No internal inconsistencies detected.", ""]

    lines += ["## 8. Critic Verification Log", "", "| Finding | Pass | Result | Note |", "|---|---|---|---|"]
    for entry in state.get("critic_log", []):
        lines.append(f"| {entry['finding_id']} | {entry['pass']} | {entry['result']} | {_md_cell(entry['note'])} |")
    rejected = state.get("rejected_findings", [])
    lines += ["", f"**Rejected by Critic:** {len(rejected)}"]
    for f in rejected:
        lines.append(f"- {f['finding_id']} ({TYPE_LABELS[f['type']]}): {f['summary']} — *{f['verification_note']}*")

    lines += ["", "## 9. Methodology", ""] + [f"{i}. {step}" for i, step in enumerate(METHODOLOGY, start=1)]
    lines += ["", "---", "", f"> {config.DISCLAIMER}", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# JSON
# --------------------------------------------------------------------------------------
def _public(finding: dict[str, Any]) -> dict[str, Any]:
    """Drop internal helper keys (those starting with '_')."""
    return {k: v for k, v in finding.items() if not k.startswith("_")}


def build_json(state: dict[str, Any]) -> str:
    payload = {
        "disclaimer": config.DISCLAIMER_PLAIN,
        "metadata": dict(_metadata_rows(state)),
        "overall_risk": state.get("overall_risk"),
        "risk_score": state.get("risk_score"),
        "executive_summary": state.get("executive_summary"),
        "findings": [_public(f) for f in state.get("findings", [])],
        "rejected_findings": [_public(f) for f in state.get("rejected_findings", [])],
        "critic_log": state.get("critic_log", []),
        "alignments": state.get("alignments", []),
        "missing": [{"clause_id": c["clause_id"], "clause_title": c["clause_title"]} for c in state.get("missing", [])],
        "added": [{"clause_id": c["clause_id"], "clause_title": c["clause_title"]} for c in state.get("added", [])],
        "kg_inconsistencies": state.get("kg_inconsistencies", []),
        "entity_diff": state.get("entity_diff", []),
        "agent_timings": state.get("agent_timings", {}),
        "disclaimer_end": config.DISCLAIMER_PLAIN,
    }
    return json.dumps(payload, indent=2, ensure_ascii=False, default=str)


# --------------------------------------------------------------------------------------
# PDF
# --------------------------------------------------------------------------------------
_PDF_REPLACEMENTS = {"↔": "<->", "→": "->", "⚠️": "", "⚠": "", "✅": "", "\ufe0f": "", "₹": "INR ",
                     "≠": "!=", "🔴": "", "🟠": "", "🟢": "", "…": "..."}


def pdf_safe(text: Any) -> str:
    """Escape for reportlab Paragraph markup and drop characters Helvetica cannot draw."""
    value = str(text if text is not None else "")
    for old, new in _PDF_REPLACEMENTS.items():
        value = value.replace(old, new)
    value = value.encode("cp1252", "replace").decode("cp1252")
    return value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def build_pdf(state: dict[str, Any]) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    styles = getSampleStyleSheet()
    body = ParagraphStyle("B", parent=styles["Normal"], fontName="Helvetica", fontSize=9, leading=12)
    small = ParagraphStyle("S", parent=body, fontSize=8, leading=10)
    h1 = ParagraphStyle("H1", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=17, spaceAfter=10)
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=12.5,
                        spaceBefore=10, spaceAfter=5, textColor=colors.HexColor("#1F3A5F"))
    h3 = ParagraphStyle("H3", parent=styles["Heading3"], fontName="Helvetica-Bold", fontSize=10, spaceBefore=6,
                        spaceAfter=3)
    red, amber = colors.HexColor("#DC3545"), colors.HexColor("#FFF3CD")
    sev_colors = {k: colors.HexColor(v) for k, v in config.SEVERITY_COLORS.items()}

    def para(text: Any, style=body) -> Paragraph:
        return Paragraph(pdf_safe(text), style)

    def disclaimer_box() -> Table:
        content = Paragraph(f'<font color="#DC3545"><b>NOT LEGAL ADVICE.</b></font> {pdf_safe(config.DISCLAIMER_BODY)}',
                            body)
        table = Table([[content]], colWidths=[16.6 * cm])
        table.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 2, red), ("BACKGROUND", (0, 0), (-1, -1), amber),
                                   ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                                   ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
        return table

    grid = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#BBBBBB")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E9ECEF"))]

    story: list[Any] = [para("AI Contract Comparison Report", h1), disclaimer_box(), Spacer(1, 8)]

    story.append(para("1. Metadata", h2))
    meta = Table([[para(k), para(v)] for k, v in _metadata_rows(state)], colWidths=[5 * cm, 11.6 * cm])
    meta.setStyle(TableStyle(grid[:2]))
    story.append(meta)

    risk = state.get("overall_risk", "Low")
    story += [para("2. Executive Summary", h2),
              Paragraph(f'<b>Overall risk: <font color="{config.SEVERITY_COLORS.get(risk, "#000000")}">{risk}</font></b>'
                        f' (weighted score {state.get("risk_score", 0)})', body), Spacer(1, 4),
              para(state.get("executive_summary", ""))]

    story.append(para("3. Risk Breakdown", h2))
    findings = state.get("findings", [])
    rows = [[para(h, small) for h in ("ID", "Type", "Clause A", "Clause B", "Severity", "Summary")]]
    style = list(grid)
    for index, f in enumerate(findings, start=1):
        rows.append([para(f["finding_id"], small), para(TYPE_LABELS[f["type"]], small),
                     para(clause_label(f, "a"), small), para(clause_label(f, "b"), small),
                     Paragraph(f'<font color="white"><b>{f["severity"]}</b></font>', small), para(f["summary"], small)])
        style.append(("BACKGROUND", (4, index), (4, index), sev_colors.get(f["severity"], colors.grey)))
    breakdown = Table(rows, colWidths=[1.1 * cm, 2.4 * cm, 3.1 * cm, 3.1 * cm, 1.6 * cm, 5.3 * cm], repeatRows=1)
    breakdown.setStyle(TableStyle(style))
    story.append(breakdown)

    story.append(para("4. Changed Clauses", h2))
    for f in _by_type(state, "changed"):
        side = Table([[para("Doc A (Baseline)", small), para("Doc B (Revised)", small)],
                      [para(f["quote_a"], small), para(f["quote_b"], small)]], colWidths=[8.3 * cm, 8.3 * cm])
        side.setStyle(TableStyle(grid))
        block = [para(f"{f['finding_id']} - {clause_label(f, 'a')} <-> {clause_label(f, 'b')}", h3),
                 Paragraph(f'Severity: <font color="{config.SEVERITY_COLORS[f["severity"]]}"><b>{f["severity"]}</b>'
                           f'</font> | Category: {pdf_safe(f["category"])} | '
                           f'{"Verified" if f.get("verified") else "Unverified"}', small),
                 Spacer(1, 3), side, Spacer(1, 3), para(f"What changed: {f['summary']}"),
                 para(f"Why it matters: {f['risk_explanation']}")]
        story.append(KeepTogether(block))
    if not _by_type(state, "changed"):
        story.append(para("No changed clauses."))

    for title, kind, side_key in (("5. Missing Clauses", "missing", "a"), ("6. Added Clauses", "added", "b")):
        story.append(para(title, h2))
        items = _by_type(state, kind)
        for f in items:
            story.append(KeepTogether([
                Paragraph(f'{pdf_safe(f["finding_id"] + " - " + clause_label(f, side_key))} - '
                          f'<font color="{config.SEVERITY_COLORS[f["severity"]]}"><b>{f["severity"]}</b></font>', h3),
                para(f'"{f[f"quote_{side_key}"]}"', small), para(f["summary"]),
                para(f"Why it matters: {f['risk_explanation']}")]))
        if not items:
            story.append(para(f"No {kind} clauses."))

    story.append(para("7. Cross-Clause Inconsistencies", h2))
    for f in _by_type(state, "inconsistency"):
        story.append(KeepTogether([
            para(f"{f['finding_id']} - {f['category']} ({f['severity']})", h3),
            para(f"{clause_label(f, 'a')}: \"{f['quote_a']}\"", small),
            para(f"{clause_label(f, 'b')}: \"{f['quote_b']}\"", small),
            para(f"Conflicting values: {f.get('value_a', '')} vs {f.get('value_b', '')}"),
            para(f["risk_explanation"])]))
    if not _by_type(state, "inconsistency"):
        story.append(para("No internal inconsistencies detected."))

    story.append(para("8. Critic Verification Log", h2))
    log_rows = [[para(h, small) for h in ("Finding", "Pass", "Result", "Note")]]
    log_rows += [[para(e["finding_id"], small), para(e["pass"], small), para(e["result"], small), para(e["note"], small)]
                 for e in state.get("critic_log", [])]
    log_table = Table(log_rows, colWidths=[1.6 * cm, 1.2 * cm, 3.4 * cm, 10.4 * cm], repeatRows=1)
    log_table.setStyle(TableStyle(grid))
    story += [log_table, Spacer(1, 4), para(f"Rejected by Critic: {len(state.get('rejected_findings', []))}")]

    story.append(para("9. Methodology", h2))
    story += [para(f"{i}. {step}", small) for i, step in enumerate(METHODOLOGY, start=1)]
    story += [Spacer(1, 12), disclaimer_box()]

    def footer(canvas, doc) -> None:  # noqa: ANN001 - reportlab callback
        canvas.saveState()
        canvas.setFont("Helvetica-Oblique", 7.5)
        canvas.drawString(2 * cm, 1.1 * cm, "Automatically generated - NOT LEGAL ADVICE")
        canvas.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"Page {doc.page}")
        canvas.restoreState()

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                            bottomMargin=1.8 * cm, title="AI Contract Comparison Report", author="AI Contract Analyzer")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buffer.getvalue()


# --------------------------------------------------------------------------------------
# Saving
# --------------------------------------------------------------------------------------
def save_reports(state: dict[str, Any], name: str = "comparison", directory: Path | None = None) -> dict[str, str]:
    """Write reports/<timestamp>_<name>.{md,pdf,json}. Returns the paths as strings."""
    directory = directory or config.REPORTS_DIR
    directory.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_") or "comparison"
    stem = directory / f"{datetime.now():%Y%m%d_%H%M%S}_{safe}"
    markdown = state.get("report_markdown") or build_markdown(state)
    paths = {"md": stem.with_suffix(".md"), "pdf": stem.with_suffix(".pdf"), "json": stem.with_suffix(".json")}
    paths["md"].write_text(markdown, encoding="utf-8")
    paths["pdf"].write_bytes(build_pdf(state))
    paths["json"].write_text(build_json(state), encoding="utf-8")
    return {k: str(v) for k, v in paths.items()}
